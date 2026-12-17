#!/usr/bin/env bash
set -euo pipefail

# Ubuntu setup script for Mininet + Open vSwitch + OpenFlow 1.3 (os-ken) + PyTorch Geometric.
sudo apt-get update
sudo apt-get install -y python3 python3-venv python3-pip git \
  mininet openvswitch-switch iperf3 graphviz

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install torch-geometric os-ken

sudo service openvswitch-switch start
echo "Environment setup complete. Verify OpenFlow 1.3 with: sudo mn --test pingall"
