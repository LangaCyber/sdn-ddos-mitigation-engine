# AI-Powered Network Intrusion & Threat Detection System (IDS)

A high-performance machine learning pipeline designed to parse network traffic logs, engineer features, and classify malicious network behavior (such as DDoS and intrusion attempts) using a Random Forest architecture. 

This project demonstrates a production-ready approach to handling tabular security telemetry, resolving categorical protocol constraints, and evaluating model efficacy via standard security metrics.

## 🚀 Key Features
- **Automated Data Engineering Pipeline:** Robust handling of network telemetry, handling missing data rows, and isolating target evaluation vectors.
- **Categorical Protocol Encoding:** Seamless transformation of non-numeric string features (e.g., `tcp`, `udp`, `http`) into machine-readable tensors via advanced Label Encoding.
- **Random Forest Core Classifier:** Implements an ensemble decision-tree model optimized to balance classification accuracy against real-time network inference latency constraints.
- **Deterministic Validation:** Split-ratio stratifying to guarantee that training datasets accurately mirror real-world attack ratios.

## 📂 Project Architecture
```text
Network-IDS-Project/
│
├── data/                    
│   └── raw/                 # Network traffic benchmark inputs (e.g., UNSW-NB15 schema)
│       └── network_traffic.csv
│
├── setup_and_run.py          # Unified pipeline execution script (ETL + Training + Evaluation)
└── README.md                # Project documentation and performance portfolio