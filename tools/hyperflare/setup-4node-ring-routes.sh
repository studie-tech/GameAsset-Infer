#!/usr/bin/env bash
# Configure full all-to-all IPv4 routing across a 4-node NVIDIA DGX Spark (GB10)
# dual-rail 200GbE ConnectX-7 closed ring (MTU 9000).
#
# Physical ring topology (2 rails per neighbor = 196.0 Gb/s verified RDMA per link):
#   Rank 0 (gx10-70a5) <-> Rank 1 (gx10-a15d): 10.200.10.2/24 <-> 10.200.10.1/24 (rail A)
#                                              10.200.11.2/24 <-> 10.200.11.1/24 (rail B)
#   Rank 1 (gx10-a15d) <-> Rank 2 (gx10-d74f): 10.200.12.1/24 <-> 10.200.12.2/24 (rail A)
#                                              10.200.13.1/24 <-> 10.200.13.2/24 (rail B)
#   Rank 2 (gx10-d74f) <-> Rank 3 (gx10-a8c3): 10.200.16.1/24 <-> 10.200.16.2/24 (rail A)
#                                              10.200.17.1/24 <-> 10.200.17.2/24 (rail B)
#   Rank 3 (gx10-a8c3) <-> Rank 0 (gx10-70a5): 10.200.14.2/24 <-> 10.200.14.1/24 (rail A)
#                                              10.200.15.2/24 <-> 10.200.15.1/24 (rail B)
#
# Required for HyperFlare / Ignition TP=4 TCP rendezvous & PyTorch distributed
# all-to-all initialization across opposite corners of the ring (rank 0 <-> rank 2,
# rank 1 <-> rank 3).
set -euo pipefail

ROLE="${1:-}"
if [ -z "$ROLE" ]; then
  echo "Usage: sudo $0 <rank0|rank1|rank2|rank3>"
  exit 1
fi

sysctl -w net.ipv4.ip_forward=1
sysctl -w net.ipv4.conf.all.rp_filter=2
sysctl -w net.ipv4.conf.default.rp_filter=2
iptables -C FORWARD -s 10.200.0.0/16 -d 10.200.0.0/16 -j ACCEPT 2>/dev/null \
  || iptables -I FORWARD 1 -s 10.200.0.0/16 -d 10.200.0.0/16 -j ACCEPT

case "$ROLE" in
  rank0)
    ip route replace 10.200.12.0/24 via 10.200.10.1
    ip route replace 10.200.13.0/24 via 10.200.11.1
    ip route replace 10.200.16.0/24 via 10.200.14.2
    ip route replace 10.200.17.0/24 via 10.200.15.2
    ;;
  rank1)
    ip route replace 10.200.14.0/24 via 10.200.10.2
    ip route replace 10.200.15.0/24 via 10.200.11.2
    ip route replace 10.200.16.0/24 via 10.200.12.2
    ip route replace 10.200.17.0/24 via 10.200.13.2
    ;;
  rank2)
    ip route replace 10.200.10.0/24 via 10.200.12.1
    ip route replace 10.200.11.0/24 via 10.200.13.1
    ip route replace 10.200.14.0/24 via 10.200.16.2
    ip route replace 10.200.15.0/24 via 10.200.17.2
    ;;
  rank3)
    ip route replace 10.200.10.0/24 via 10.200.14.1
    ip route replace 10.200.11.0/24 via 10.200.15.1
    ip route replace 10.200.12.0/24 via 10.200.16.1
    ip route replace 10.200.13.0/24 via 10.200.17.1
    ;;
  *)
    echo "Unknown role: $ROLE (expected rank0|rank1|rank2|rank3)"
    exit 1
    ;;
esac

echo "Configured 4-node 200GbE ring routes for $ROLE."
