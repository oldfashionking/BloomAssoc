# BloomAssoc

Implementation and real-world dataset (**WiProbe36**) for the paper:

> **BloomAssoc: Online association of randomized MAC addresses for multiple Wi-Fi devices**

## Overview

**BloomAssoc** is a two-stage online framework for associating Wi-Fi probe request frames under MAC address randomization across multi-sniffer deployments:

1. **Stage 1 — Time-out Bloom Filter Frame Buffering (`frame_buffering.py`)**: Receives raw 802.11 probe request frames forwarded over UDP from multiple LAN sniffers, eliminates cross-sniffer duplicates in $O(1)$ time using a metadata-storing time-out Bloom filter (`XXH3-64`, $m = 10{,}000$, $k = 2$), and schedules unique frames via an adaptive time-out-driven FIFO queue ($\Delta T_0 = 2.0\text{ s}$, $n = 20$, $\eta = 1.5$).
2. **Stage 2 — Hybrid Intra-burst & Inter-burst Frame Association (`frame_association.py`)**: Resolves intra-burst frames directly via MAC matching without invoking the neural network, and invokes a 3-layer Siamese deep metric learning encoder trained with contrastive loss ($\gamma = 6.0$, association threshold $\theta = 0.5$) only when the MAC address changes across bursts.

## Repository Structure

```text
BloomAssoc/
├── frame_buffering.py        # Stage 1: LAN multi-sniffer UDP receiver & Time-out Bloom Filter
├── frame_association.py      # Stage 2: IE feature extraction, Siamese DML encoder & Algorithm 1
├── configs/
│   └── default.yaml          # Default parameters matching Section VI-A of the paper
├── pretrained/
│   └── siamese_model.pth     # Pretrained Siamese encoder weights (87-dim IE input -> 256-dim)
├── data/
│   └── WiProbe36/
│       ├── wiprobe36_features.csv   # Extracted IE features from 36 Wi-Fi devices
│       └── pcap/                    # Anonymized per-device 802.11 PCAPs (device_01..device_36)
├── requirements.txt
└── README.md
```

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

### 1. Stage 1 Only (Online Multi-Sniffer Deduplication)

Listen for raw 802.11 probe request frames forwarded over UDP by LAN sniffers:

```bash
python frame_buffering.py \
  --host 0.0.0.0 \
  --ports 8001 8002 8003 8004 8005 \
  --m 10000 --k 2 --delta-t0 2.0 --history-n 20 --eta 1.5
```

### 2. Full Online Pipeline (Stage 1 + Stage 2 Association)

Run online multi-sniffer frame buffering coupled with hybrid intra-burst MAC matching and inter-burst Siamese association:

```bash
python frame_association.py \
  --host 0.0.0.0 \
  --ports 8001 8002 8003 8004 8005 \
  --model pretrained/siamese_model.pth \
  --theta 0.5
```

## WiProbe36 Dataset

`data/WiProbe36/` contains anonymized real-world probe request frames collected from **36 modern Wi-Fi devices** operating at 2.412 GHz with MAC address randomization enabled:

- `wiprobe36_features.csv`: Extracted probe request features across 36 anonymized device IDs (`device_01`–`device_36`), including IE fields, timestamps, randomized MAC addresses, sequence numbers, and RSSI.
- `pcap/device_01.pcap`–`device_36.pcap`: Anonymized 802.11 probe request captures with all non-empty SSID fields cleared to protect privacy while preserving capability and vendor IEs.

All default hyperparameters used in Section VI are documented in `configs/default.yaml`.
