# Week 4 — Scan DRC (Proposal Stage 3)

Student: Sai Ganesh Reddy Charian | Course: ECE 506 Project (3 credits), Portland State University | Instructor: Prof. Venkatesh Patil | Submitted: Dec 1, 2026

## Overview
Scan design rules were run on the netlist and the scan chains were traced to confirm that every flip-flop is controllable and observable.

## File Catalog
| Relative Path | Description | Proposal Item |
|---|---|---|
| drc_fn.do, drc_fn2.do | Tessent scripts running report_flattener_rules | Stage 3 |
| logs/drc_fn.log, logs/drc_fn2.log | DRC logs | Stage 3 |
| reports/fn4_all.txt | All 378 FN4 messages (checked: every one is a library notifier net) | Stage 3 |

## Results
| Check | Result |
|---|---|
| Scannable flops | 378 |
| Scan clock off-state check | Passed |
| Clock stability | Passed for 378 cells |
| FN1 / FN4 | FN1 x1, FN4 x378; every message is the unused `notifier` net inside the SKY130 flop library model (warning level) |
| Other flattening rules (FN2-FN9, FP1-FP13, FG1-FG8) | 0 fails, including the error-level FG rules |
| Power-pin warnings | About 1,600 "unused net in DFT library model" messages, all library power pins (VPWR, VGND, VPB, VNB) |
| Patterns-context DRC on the scan netlist (Week 6) | 4 chains traced (95/95/94/94, 378 cells), load_unload simulation OK; FN1 x2, FN4 x382 |
| EDT netlist (Week 5) | FN1 x4, FN4 x433, same kind |

No structural violations needed fixing.

## Commands Used
| Command | Meaning |
|---|---|
| set_system_mode analysis | run the DRC and enter analysis mode |
| report_flattener_rules [rule [violation \| -Verbose]] | list violations of the flattening rules (FN1, FN4, ...) |
| report_scan_chains | chain lengths and ports |
