#!/usr/bin/env python3
"""Stage 2 (Intra-burst and Inter-burst Frame Association) of BloomAssoc.

Implements Section V and Algorithm 1 of the paper:
  - IE feature extraction for the six retained stable & discriminative fields
    (R_j < 0.05, G_j > 0.05): Supported Rates, HT Capabilities, Extended
    Capabilities, VHT Capabilities, HE Capabilities, and Vendor Specific.
  - Siamese deep metric learning encoder (3-layer 256-dim MLP) trained with
    contrastive loss (margin gamma = 6.0).
  - Hybrid online association (Algorithm 1): resolves intra-burst frames via
    direct MAC matching without invoking the neural encoder, and invokes the
    Siamese encoder only for inter-burst frames when the MAC address changes.

Default parameters match Section VI-A of the paper:
    input_dim = 87, gamma = 6.0, theta = 0.5.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from scapy.layers.dot11 import Dot11Elt, RadioTap

from frame_buffering import BufferedFrame, OnlineFrameBufferServer, TimeOutBloomFilter


# Fixed byte budgets for the six IE fields selected by R_j < 0.05 and G_j > 0.05.
SELECTED_IE_SCHEMA: Tuple[Tuple[str, int, Optional[int], int], ...] = (
    # (name, element_id, ext_id_or_None, aligned_byte_length)
    ("Supported Rates", 1, None, 8),
    ("HT Capabilities", 45, None, 26),
    ("Extended Capabilities", 127, None, 11),
    ("VHT Capabilities", 191, None, 12),
    ("HE Capabilities", 255, 35, 16),
    ("Vendor Specific", 221, None, 14),
)
DEFAULT_INPUT_DIM: int = sum(item[3] for item in SELECTED_IE_SCHEMA)  # 87


def extract_ie_vector(
    packet: RadioTap,
    schema: Sequence[Tuple[str, int, Optional[int], int]] = SELECTED_IE_SCHEMA,
) -> np.ndarray:
    """Extract and byte-align the selected IE fields from a Probe Request frame.

    Missing or shorter fields are padded with zeros to produce a fixed-length
    vector (87 dimensions under the default schema).
    """
    captured: Dict[Tuple[int, Optional[int]], bytes] = {}
    elt = packet.getlayer(Dot11Elt)
    while elt is not None:
        eid = int(elt.ID)
        payload = bytes(elt.info or b"")
        if eid == 255 and len(payload) >= 1:
            key = (255, int(payload[0]))
            body = payload[1:]
        else:
            key = (eid, None)
            body = payload
        # Keep the first occurrence per IE field (concatenate Vendor Specific if repeated).
        if key not in captured:
            captured[key] = body
        elif eid == 221:
            captured[key] += body
        elt = elt.payload.getlayer(Dot11Elt) if elt.payload else None

    parts: List[np.ndarray] = []
    for _, eid, ext_id, width in schema:
        raw = captured.get((eid, ext_id), b"")[:width]
        vec = np.zeros(width, dtype=np.float32)
        if raw:
            vec[: len(raw)] = np.frombuffer(raw, dtype=np.uint8).astype(np.float32)
        parts.append(vec)
    return np.concatenate(parts, axis=0)


class SharedNetwork(nn.Module):
    """Three-layer fully connected IE feature encoder (Section V-C)."""

    def __init__(self, input_dim: int = DEFAULT_INPUT_DIM, hidden_dim: int = 256) -> None:
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return torch.relu(self.fc3(x))


class SiameseNetwork(nn.Module):
    """Siamese deep metric learning network with shared encoder weights."""

    def __init__(self, input_dim: int = DEFAULT_INPUT_DIM, hidden_dim: int = 256) -> None:
        super().__init__()
        self.shared_network = SharedNetwork(input_dim=input_dim, hidden_dim=hidden_dim)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.shared_network(x)

    def forward(
        self, x1: torch.Tensor, x2: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.shared_network(x1), self.shared_network(x2)


class ContrastiveLoss(nn.Module):
    """Contrastive loss (Eq. 8) with margin gamma (default gamma = 6.0)."""

    def __init__(self, margin: float = 6.0) -> None:
        super().__init__()
        self.margin = float(margin)

    def forward(
        self, emb1: torch.Tensor, emb2: torch.Tensor, labels: torch.Tensor
    ) -> torch.Tensor:
        # labels: 1 for positive (same-device) pairs, 0 for negative pairs.
        distances = torch.pairwise_distance(emb1, emb2, p=2)
        pos_term = labels * distances.pow(2)
        neg_term = (1.0 - labels) * torch.clamp(self.margin - distances, min=0.0).pow(2)
        return 0.5 * torch.mean(pos_term + neg_term)


def load_pretrained_encoder(
    model_path: Path,
    input_dim: int = DEFAULT_INPUT_DIM,
    device: str = "cpu",
) -> SharedNetwork:
    """Load pretrained Siamese encoder weights (e.g., siamese_model.pth)."""
    encoder = SharedNetwork(input_dim=input_dim).to(device)
    state = torch.load(model_path, map_location=device)
    if any(k.startswith("shared_network.") for k in state):
        state = {
            k.replace("shared_network.", "", 1): v
            for k, v in state.items()
            if k.startswith("shared_network.")
        }
    encoder.load_state_dict(state)
    encoder.eval()
    return encoder


@dataclass
class DeviceQueue:
    """Association queue Q_i representing one logical Wi-Fi device."""

    queue_id: int
    active_mac: str
    tail_embedding: np.ndarray
    frames: List[Tuple[float, str]] = field(default_factory=list)


class HybridOnlineAssociator:
    """Hybrid intra-burst and inter-burst online associator (Algorithm 1)."""

    def __init__(
        self,
        encoder: SharedNetwork,
        theta: float = 0.5,
        device: str = "cpu",
    ) -> None:
        self.encoder = encoder.to(device)
        self.encoder.eval()
        self.theta = float(theta)
        self.device = device

        # D: list of logical device queues; L: active MAC -> queue index lookup.
        self.queues: List[DeviceQueue] = []
        self.mac_to_queue: Dict[str, int] = {}

        # Runtime counters for the two association paths.
        self.intra_burst_hits = 0
        self.inter_burst_calls = 0

    @torch.no_grad()
    def _encode_vector(self, ie_vector: np.ndarray) -> np.ndarray:
        tensor = torch.from_numpy(ie_vector.astype(np.float32)).unsqueeze(0).to(self.device)
        return self.encoder(tensor).squeeze(0).cpu().numpy()

    def associate(
        self, mac: str, ie_vector: np.ndarray, timestamp: float = 0.0
    ) -> int:
        """Associate one dequeued frame and return its assigned logical device ID."""
        mac = mac.lower()

        # Case 1: first frame initializes the first association queue.
        if not self.queues:
            emb = self._encode_vector(ie_vector)
            self.inter_burst_calls += 1
            q = DeviceQueue(
                queue_id=0,
                active_mac=mac,
                tail_embedding=emb,
                frames=[(timestamp, mac)],
            )
            self.queues.append(q)
            self.mac_to_queue[mac] = 0
            return 0

        # Case 2 (Intra-burst path): direct MAC matching without neural inference.
        if mac in self.mac_to_queue:
            qid = self.mac_to_queue[mac]
            self.queues[qid].frames.append((timestamp, mac))
            self.intra_burst_hits += 1
            return qid

        # Case 3 (Inter-burst path): encode IE features and compare with queue tails.
        emb = self._encode_vector(ie_vector)
        self.inter_burst_calls += 1

        nearest_qid = -1
        min_dist = float("inf")
        for q in self.queues:
            dist = float(np.linalg.norm(emb - q.tail_embedding))
            if dist < min_dist:
                min_dist = dist
                nearest_qid = q.queue_id

        if min_dist <= self.theta:
            target = self.queues[nearest_qid]
            # Update L[i_min] <- mac_f so subsequent frames in the new burst hit MAC matching.
            if self.mac_to_queue.get(target.active_mac) == nearest_qid:
                del self.mac_to_queue[target.active_mac]
            target.active_mac = mac
            target.tail_embedding = emb
            target.frames.append((timestamp, mac))
            self.mac_to_queue[mac] = nearest_qid
            return nearest_qid

        # Distance exceeds threshold theta -> create a new logical device queue.
        new_qid = len(self.queues)
        new_q = DeviceQueue(
            queue_id=new_qid,
            active_mac=mac,
            tail_embedding=emb,
            frames=[(timestamp, mac)],
        )
        self.queues.append(new_q)
        self.mac_to_queue[mac] = new_qid
        return new_qid

    def associate_buffered_frame(self, frame: BufferedFrame) -> int:
        """Stage-1 -> Stage-2 callback hook for OnlineFrameBufferServer."""
        ie_vector = extract_ie_vector(frame.packet)
        qid = self.associate(frame.mac, ie_vector, timestamp=frame.first_seen)
        print(
            f"[Assoc] t={frame.first_seen:.6f} mac={frame.mac} -> "
            f"device_queue={qid} (intra_hits={self.intra_burst_hits}, "
            f"inter_calls={self.inter_burst_calls})"
        )
        return qid


def evaluate_v_measure(
    true_labels: Sequence[int], pred_labels: Sequence[int]
) -> Tuple[float, float, float]:
    """Compute Homogeneity, Completeness, and V-measure (Section VI-A)."""
    from sklearn.metrics import homogeneity_completeness_v_measure

    h, c, v = homogeneity_completeness_v_measure(true_labels, pred_labels)
    return float(h), float(c), float(v)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="BloomAssoc end-to-end online buffering + hybrid association."
    )
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--ports", type=int, nargs="+", default=[8001, 8002, 8003, 8004, 8005])
    parser.add_argument("--model", type=Path, default=Path("pretrained/siamese_model.pth"))
    parser.add_argument("--theta", type=float, default=0.5, help="Association distance threshold.")
    parser.add_argument("--m", type=int, default=10_000, help="Bloom filter array size.")
    parser.add_argument("--k", type=int, default=2, help="Number of XXH3-64 hashes.")
    parser.add_argument("--delta-t0", type=float, default=2.0, help="Initial Delta_T0 (s).")
    parser.add_argument("--history-n", type=int, default=20, help="Adaptive history length n.")
    parser.add_argument("--eta", type=float, default=1.5, help="Adaptive scaling factor eta.")
    args = parser.parse_args()

    encoder = load_pretrained_encoder(args.model)
    associator = HybridOnlineAssociator(encoder=encoder, theta=args.theta)
    bloom_filter = TimeOutBloomFilter(
        m=args.m,
        k=args.k,
        delta_t0=args.delta_t0,
        history_n=args.history_n,
        eta=args.eta,
    )
    server = OnlineFrameBufferServer(
        host=args.host,
        ports=args.ports,
        bloom_filter=bloom_filter,
        on_frame_ready=associator.associate_buffered_frame,
    )
    server.start()


if __name__ == "__main__":
    main()
