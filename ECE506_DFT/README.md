# ECE 506 — DFT Implementation for an INT8 3x3 Conv2D Hardware Accelerator

Student: Sai Ganesh Reddy Charian | Course: ECE 506 Project (3 credits), Portland State University | Instructor: Prof. Venkatesh Patil | Submitted: Dec 1, 2026
GitHub: https://github.com/ganeshreddy-4149/Hardware-for-AI-and-ML (folder `ECE506_DFT`)
Final report: [`ECE506_Final_Report.pdf`](ECE506_Final_Report.pdf)

## Overview
This folder holds the Design-for-Test (DFT) flow applied to the INT8 3x3 Conv2D accelerator (`conv2d_top`, M4 RTL from ECE 410/510) using Siemens Tessent Shell 2026.1-p1 and Questa 2024.2 on the MCECS cluster (deimos.ece.pdx.edu). The M4 RTL was synthesized to SKY130 cells (Yosys), scan-inserted into 4 chains, checked with scan DRC, extended with EDT compression (8 chains, 1 input / 1 output channel, IJTAG control network), and tested with stuck-at ATPG whose patterns were simulated in Questa. Post-DFT cell area was measured for every version. The RTL itself was not modified.

## Final Results
| Metric | Scan (4 chains) | EDT (8 chains) |
|---|---|---|
| Test coverage (stuck-at) | 99.93% | 98.87% total / 99.57% total relevant |
| Fault coverage | 99.62% | 98.53% / 99.23% |
| Test patterns | 182 | 214 (219 simulated) |
| Scan data volume | 69,540 bits | 14,625 bits (4.8x less) |
| Pattern simulation (Questa) | parallel: no errors | parallel and serial: pass 2, fail 0 |
| Cell area (um^2, liberty) | 50,537.22 (+5.26%) | 52,791.88 (+9.96%) |

Baseline (no DFT) cell area: 48,012.30 um^2 (5,961 cells, 378 flops). Area is Yosys liberty area, pre-layout.

## Repository Structure
```
ECE506_DFT/
├── README.md                  # this file
├── ECE506_Final_Report.pdf    # final report (Weeks 1-8)
├── library/sky130/            # Tessent cell library for SKY130 (sky130_scan.atpglib)
├── testing_logs/              # Week 1 vendor-example logs
├── week_1/                    # tool setup and validation
├── week_2/                    # RTL audit
├── week_3/                    # synthesis and scan insertion
├── week_4/                    # scan DRC
├── week_5/                    # EDT compression
├── week_6/                    # stuck-at ATPG and pattern simulation
├── week_7/                    # post-DFT area analysis
└── week_8/                    # comparison and report
```

## Weekly Summary
| Week | Proposal stage | Work | Key result |
|---|---|---|---|
| 1 | Stage 1 | Tessent and Questa setup, SKY130 library, vendor example | Tools validated (vendor example 4/4 pass) |
| 2 | Stage 1 | RTL audit | One clock, synchronous reset, no async resets |
| 3 | Stage 2 | Synthesis and scan insertion | 378 scan flops, 4 chains 95/95/94/94 |
| 4 | Stage 3 | Scan DRC | No error-level violations |
| 5 | Stage 4 | EDT compression | 8 chains, 1 in / 1 out channel |
| 6 | Stage 4 | Stuck-at ATPG | 99.93% (scan), 98.87% / 99.57% (EDT) |
| 7 | Stage 5 | Post-DFT area | +5.26% (scan), +9.96% (EDT + scan) |
| 8 | Stage 5 | Comparison and report | Final report and documentation |

## Quick Start (reproduce on deimos)
All scripts were run from one working directory (`week_3/` on deimos, with `library/` one level up). They were copied into the week folders for organization; to rerun, copy a week's scripts back into that working directory.
```
source ~/.bashrc
# 1. Scan insertion and ATPG tool run, in this order
tessent -shell -log logs/scan_m4i.log -replace -dofile run_scan_m4i.do      # week_3
tessent -shell -log logs/atpg_stuck.log -replace -dofile atpg_stuck.do      # week_6
# 2. EDT
tessent -shell -log logs/edt_insert.log -replace -dofile edt_insert.do      # week_5
yowasp-yosys -s synth_edt.ys -l logs/synth_edt.log                           # week_5
tessent -shell -log logs/scan_edt.log -replace -dofile run_scan_edt.do      # week_5
tessent -shell -log logs/atpg_edt.log -replace -dofile atpg_edt.do          # week_6
```
(`tessent` is at `/pkgs/mentor/tessent/tessent_2026.1-p1/bin/tessent`.)

## Tools and Versions
Siemens Tessent Shell 2026.1-p1; Siemens Questa 2024.2 (simulator 2024.05); Yosys 0.71 (YoWASP build); sv2v; SkyWater SKY130A PDK (sky130_fd_sc_hd), installed with ciel.

## Notes
- Week 1 used the Tessent vendor example flow to validate the tools. It is not the Conv2D design.
- Latches in the EDT/IJTAG logic were mapped to the negedge flop `dfrtn_1` because the libcomp-built Tessent library black-boxed the SKY130 latch model (details in week_5).
- The baseline of 10,305 cells in the proposal is the OpenLane post-layout count; the 5,961 cells here are the pre-layout Yosys netlist, so the two are not directly comparable.

## References
- Siemens Tessent TestKompress: https://eda.sw.siemens.com/en-US/ic/tessent/test/testkompress
- Siemens Tessent IJTAG: https://eda.sw.siemens.com/en-US/ic/tessent/test/ijtag
- SkyWater SKY130 PDK: https://github.com/google/skywater-pdk
- YoWASP Yosys: https://github.com/YoWASP/yosys
- Conv2D accelerator (M4): https://github.com/ganeshreddy-4149/Hardware-for-AI-and-ML/tree/main/project/m4
