# Week 7 — Post-DFT Area Analysis (Proposal Stage 5)

Student: Sai Ganesh Reddy Charian | Course: ECE 506 Project (3 credits), Portland State University | Instructor: Prof. Venkatesh Patil | Submitted: Dec 1, 2026

## Overview
Cell area of each version of the design was measured from the SKY130 liberty cell areas with Yosys `stat -liberty` (pre-layout).

## File Catalog
| Relative Path | Description | Proposal Item |
|---|---|---|
| reports/area_edt_synth.txt | EDT netlist before scan connection (hierarchical area report) | Stage 5 |
| reports/area_edt_scan.txt | EDT + scan netlist (hierarchical area report) | Stage 5 |
| ../week_3/reports/area_conv2d_top_m4_synth2.txt, area_conv2d_top_scan_i.txt | Baseline and scan-only reports | Stage 5 |

## Results
| Version | Area (um^2) | vs baseline | Content |
|---|---|---|---|
| Baseline (no DFT) | 48,012.30 | - | 5,961 cells, 378 dfxtp_1 |
| Scan, 4 chains | 50,537.22 | +5.26% | 378 sdfxtp_1, 4 dfrtn_1, 5,969 cells |
| EDT, before scan connection | 50,106.81 | +4.36% | EDT + IJTAG logic about 2,091 um^2; 418 dfxtp_1, 7 dfrtn_1 |
| EDT + scan, 8 chains | 52,791.88 | +9.96% | 378 sdfxtp_1, 40 dfxtp_1, 15 dfrtn_1; +4.46% over scan only |

A scan flop sdfxtp_1 (about 26.3 um^2) is about 31% larger than dfxtp_1 (about 20.0 um^2); 378 flops account for most of the scan overhead.

## How to Reproduce
```
yowasp-yosys -s synth_edt.ys -l logs/synth_edt.log     # writes reports/area_edt_synth.txt (week_5)
# stat -liberty on the scan netlists gives area_edt_scan.txt and area_conv2d_top_scan_i.txt
```

## Notes
These are pre-layout liberty areas from Yosys. The 10,305-cell figure in the proposal is the OpenLane post-layout count and is not directly comparable to the Yosys cell counts above.
