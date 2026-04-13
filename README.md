# SDN-DDoS Detection Project

This repository contains the analysis and implementation of a Machine Learning-based system for detecting DDoS (Distributed Denial of Service) attacks within Software-Defined Networking (SDN) environments.

## Project Structure

The project is divided into two main components:

* **Analysis/**: Contains Jupyter Notebooks and scripts used for data exploration, feature engineering, and model evaluation using the CICDDoS2019 dataset.
* **PoC (Proof of Concept)/**: Implementation of the detection logic intended for SDN controllers (like Ryu or ONOS) to monitor and mitigate attack traffic in real-time.

## Features

* **Multi-Class Classification**: Detection of various DDoS attack vectors (DNS, MSSQL, Syn, TFTP, NTP, SSDP).
* **Machine Learning Models**: Implementation of Random Forest and K-Nearest Neighbors (KNN) for high-accuracy traffic classification.
* **Preprocessing Pipeline**: Automated cleaning and balancing of network traffic features from the CICDDoS2019 CSV datasets.

## Requirements

* Python 3.x
* Scikit-learn
* Pandas / Numpy
* Jupyter Notebook (for analysis)

## How to Use

1. **Analysis**: Navigate to the `Analysis/` folder to view the model training process.
2. **Models**: Pre-trained models are stored as `.pkl` files (ensure these are handled via Git LFS or stored locally due to size).
3. **Detection**: Run the scripts in the `PoC/` directory to simulate network traffic monitoring.

## Dataset Reference

This work utilizes the **CICDDoS2019** dataset provided by the Canadian Institute for Cybersecurity (CIC). Due to GitHub file size limitations, the raw `.csv` files are not included in this repository.

---
**Author:** Paco Ortega  
**University:** Universidad de Málaga (UMA)
