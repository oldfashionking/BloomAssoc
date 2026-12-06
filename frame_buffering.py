#!/usr/bin/env python3
"""Online multi-sniffer duplicate-frame filtering with a Time-out Bloom Filter.

Implements Stage 1 (Frame Buffering) of BloomAssoc:
  - Receives raw 802.11 Probe Request frames forwarded over UDP from multiple
    LAN sniffers.
  - Detects and eliminates cross-sniffer duplicate frames in O(1) time using a
    metadata-storing Time-out Bloom Filter with XXH3-64 hashing.
  - Schedules unique frames via a time-out-driven FIFO queue with an adaptive
    buffering window: Delta_T = max(Delta_t_1, ..., Delta_t_n) * eta.

Default parameters match Section VI-A of the paper:
    m = 10,000, k = 2, Delta_T0 = 2.0 s, n = 20, eta = 1.5.
"""

from __future__ import annotations

import argparse
import binascii
import queue
import signal
import socket
import struct
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, Deque, List, Optional, Sequence, Tuple

import xxhash
from scapy.layers.dot11 import Dot11, Dot11ProbeReq, RadioTap


DEFAULT_HASH_SEEDS: Tuple[int, ...] = (
    0x9E3779B185EBCA87,
    0xC2B2AE3D27D4EB4F,
    0x165667B19E3779F9,
    0x85EBCA77C2B2AE63,
    0x27D4EB2F165667C5,
)


@dataclass
class BufferedFrame:
    """A unique probe request frame buffered in the frame queue."""

    key: bytes
    mac: str
    seq_num: int
    first_seen: float
    sniffer_port: int
    raw_bytes: bytes
    packet: RadioTap


def parse_probe_request(raw_bytes: bytes) -> Optional[Tuple[RadioTap, bytes, str, int]]:
    """Parse a raw RadioTap packet and extract the 8-byte (MAC || Seq) hash key.

    Returns ``None`` if the packet is malformed or not a valid 802.11 Probe Request.
    """
    try:
        pkt = RadioTap(raw_bytes)
    except Exception:
        return None

    if not pkt.haslayer(Dot11ProbeReq):
        return None

    dot11 = pkt.getlayer(Dot11)
    if dot11 is None or not dot11.addr2 or dot11.SC is None:
        return None

    mac = dot11.addr2.lower()
    seq_num = (int(dot11.SC) >> 4) & 0x0FFF
    try:
        mac_bytes = binascii.unhexlify(mac.replace(":", ""))
    except (binascii.Error, ValueError):
        return None
    if len(mac_bytes) != 6:
        return None

    # 8-byte key: 6-byte source MAC || 2-byte big-endian sequence number
    key = mac_bytes + struct.pack(">H", seq_num)
    return pkt, key, mac, seq_num


class TimeOutBloomFilter:
    """Time-out Bloom Filter coupled with an adaptive time-out frame queue."""

    def __init__(
        self,
        m: int = 10_000,
        k: int = 2,
        delta_t0: float = 2.0,
        history_n: int = 20,
        eta: float = 1.5,
        seeds: Sequence[int] = DEFAULT_HASH_SEEDS,
    ) -> None:
        if k > len(seeds):
            raise ValueError(f"k={k} exceeds available hash seeds ({len(seeds)}).")
        self.m = m
        self.k = k
        self.seeds = tuple(seeds[:k])
        self.delta_t = float(delta_t0)
        self.history_n = history_n
        self.eta = float(eta)

        # Each slot stores (key, last_timestamp) or None when empty.
        self.slots: List[Optional[Tuple[bytes, float]]] = [None] * self.m
        self.frame_queue: Deque[BufferedFrame] = deque()
        self.recent_spans: Deque[float] = deque(maxlen=self.history_n)

        # Runtime statistics
        self.total_incoming = 0
        self.duplicates_dropped = 0
        self.unique_dequeued = 0

    def _hash_positions(self, key: bytes) -> List[int]:
        """Compute k array indices via h_i(f) = XXH3_{s_i}(key(f)) mod m."""
        return [xxhash.xxh3_64_intdigest(key, seed=s) % self.m for s in self.seeds]

    def process_frame(
        self,
        packet: RadioTap,
        key: bytes,
        mac: str,
        seq_num: int,
        timestamp: float,
        sniffer_port: int,
        raw_bytes: bytes,
    ) -> bool:
        """Check an incoming frame for duplicates and insert if new.

        Returns ``True`` if the frame is accepted as new, or ``False`` if dropped
        as a duplicate.
        """
        self.total_incoming += 1
        positions = self._hash_positions(key)

        has_empty = any(self.slots[pos] is None for pos in positions)
        if not has_empty:
            # Verify metadata across the k slots to prevent false positives.
            is_duplicate = any(
                self.slots[pos] is not None and self.slots[pos][0] == key
                for pos in positions
            )
            if is_duplicate:
                self.duplicates_dropped += 1
                # Refresh slots with the latest arrival timestamp for Delta_T updates.
                for pos in positions:
                    self.slots[pos] = (key, timestamp)
                return False

        # New frame (either at least one empty slot or a hash collision).
        for pos in positions:
            self.slots[pos] = (key, timestamp)

        self.frame_queue.append(
            BufferedFrame(
                key=key,
                mac=mac,
                seq_num=seq_num,
                first_seen=timestamp,
                sniffer_port=sniffer_port,
                raw_bytes=raw_bytes,
                packet=packet,
            )
        )
        return True

    def pop_expired(self, now: float) -> List[BufferedFrame]:
        """Dequeue frames whose dwell time exceeds Delta_T and update Bloom slots."""
        ready: List[BufferedFrame] = []
        while self.frame_queue and (now - self.frame_queue[0].first_seen) > self.delta_t:
            frame = self.frame_queue.popleft()
            positions = self._hash_positions(frame.key)

            last_seen = frame.first_seen
            for pos in positions:
                slot = self.slots[pos]
                if slot is not None and slot[0] == frame.key:
                    if slot[1] > last_seen:
                        last_seen = slot[1]
                    # Clear only if the slot still belongs to this dequeued frame.
                    self.slots[pos] = None

            # Update adaptive buffering window Delta_T = max(Delta_t_1..n) * eta.
            span = last_seen - frame.first_seen
            if span > 0.0:
                self.recent_spans.append(span)
                self.delta_t = max(self.recent_spans) * self.eta

            self.unique_dequeued += 1
            ready.append(frame)
        return ready

    def flush_all(self) -> List[BufferedFrame]:
        """Flush all remaining buffered frames on shutdown."""
        return self.pop_expired(float("inf"))


class UDPSnifferReceiver(threading.Thread):
    """Receives raw 802.11 probe request frames from one LAN sniffer over UDP."""

    def __init__(
        self,
        host: str,
        port: int,
        inbox: "queue.Queue[Tuple[bytes, float, int]]",
        stop_event: threading.Event,
        recv_buf_size: int = 4096,
    ) -> None:
        super().__init__(name=f"sniffer-udp-{port}", daemon=True)
        self.host = host
        self.port = port
        self.inbox = inbox
        self.stop_event = stop_event
        self.recv_buf_size = recv_buf_size

    def run(self) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((self.host, self.port))
        sock.settimeout(0.2)
        print(f"[Receiver] Listening for sniffer UDP stream on {self.host}:{self.port}")
        try:
            while not self.stop_event.is_set():
                try:
                    data, _ = sock.recvfrom(self.recv_buf_size)
                except socket.timeout:
                    continue
                except OSError:
                    break
                self.inbox.put((data, time.time(), self.port))
        finally:
            sock.close()


class OnlineFrameBufferServer:
    """Aggregates multi-sniffer LAN UDP streams and filters duplicates online."""

    def __init__(
        self,
        host: str,
        ports: Sequence[int],
        bloom_filter: TimeOutBloomFilter,
        on_frame_ready: Optional[Callable[[BufferedFrame], None]] = None,
    ) -> None:
        self.host = host
        self.ports = list(ports)
        self.bloom_filter = bloom_filter
        self.on_frame_ready = on_frame_ready or self._default_handler
        self.inbox: "queue.Queue[Tuple[bytes, float, int]]" = queue.Queue()
        self.stop_event = threading.Event()
        self.receivers: List[UDPSnifferReceiver] = []

    @staticmethod
    def _default_handler(frame: BufferedFrame) -> None:
        """Default downstream callback for each deduplicated frame."""
        print(
            f"[Ready] t={frame.first_seen:.6f} mac={frame.mac} "
            f"seq={frame.seq_num} sniffer_port={frame.sniffer_port}"
        )

    def start(self) -> None:
        """Start UDP listener threads and run the online filtering loop."""
        for port in self.ports:
            receiver = UDPSnifferReceiver(
                self.host, port, self.inbox, self.stop_event
            )
            receiver.start()
            self.receivers.append(receiver)

        print(
            f"[BloomAssoc] Stage-1 buffering active "
            f"(m={self.bloom_filter.m}, k={self.bloom_filter.k}, "
            f"Delta_T0={self.bloom_filter.delta_t:.2f}s, "
            f"n={self.bloom_filter.history_n}, eta={self.bloom_filter.eta})"
        )

        try:
            while not self.stop_event.is_set():
                try:
                    raw_bytes, ts, port = self.inbox.get(timeout=0.05)
                    parsed = parse_probe_request(raw_bytes)
                    if parsed is not None:
                        pkt, key, mac, seq_num = parsed
                        self.bloom_filter.process_frame(
                            pkt, key, mac, seq_num, ts, port, raw_bytes
                        )
                except queue.Empty:
                    pass

                # Schedule any frames whose dwell time exceeds Delta_T.
                for frame in self.bloom_filter.pop_expired(time.time()):
                    self.on_frame_ready(frame)
        finally:
            self.stop()

    def stop(self) -> None:
        """Stop all UDP receivers and flush remaining buffered frames."""
        if not self.stop_event.is_set():
            self.stop_event.set()
        for receiver in self.receivers:
            receiver.join(timeout=1.0)
        for frame in self.bloom_filter.flush_all():
            self.on_frame_ready(frame)

        bf = self.bloom_filter
        print(
            f"\n[Summary] incoming={bf.total_incoming}, "
            f"duplicates_dropped={bf.duplicates_dropped}, "
            f"unique_forwarded={bf.unique_dequeued}, "
            f"final_Delta_T={bf.delta_t * 1000.0:.2f} ms"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="BloomAssoc Stage 1: Online multi-sniffer LAN deduplication."
    )
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Bind IP address.")
    parser.add_argument(
        "--ports",
        type=int,
        nargs="+",
        default=[8001, 8002, 8003, 8004, 8005],
        help="UDP ports receiving probe requests from LAN sniffers.",
    )
    parser.add_argument("--m", type=int, default=10_000, help="Bloom filter array size.")
    parser.add_argument("--k", type=int, default=2, help="Number of XXH3-64 hashes.")
    parser.add_argument(
        "--delta-t0",
        type=float,
        default=2.0,
        help="Initial adaptive buffering window Delta_T0 in seconds.",
    )
    parser.add_argument(
        "--history-n",
        type=int,
        default=20,
        help="History length n for adaptive Delta_T updates.",
    )
    parser.add_argument(
        "--eta",
        type=float,
        default=1.5,
        help="Scaling factor eta for adaptive Delta_T updates.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    bloom_filter = TimeOutBloomFilter(
        m=args.m,
        k=args.k,
        delta_t0=args.delta_t0,
        history_n=args.history_n,
        eta=args.eta,
    )
    server = OnlineFrameBufferServer(args.host, args.ports, bloom_filter)

    def _handle_sigint(_signum, _frame) -> None:
        server.stop_event.set()

    signal.signal(signal.SIGINT, _handle_sigint)
    server.start()


if __name__ == "__main__":
    main()
