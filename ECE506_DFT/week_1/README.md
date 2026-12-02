# Week 1 — Tool Setup and Validation (Proposal Stage 1)

Student: Sai Ganesh Reddy Charian | Course: ECE 506 Project (3 credits), Portland State University | Instructor: Prof. Venkatesh Patil | Submitted: Dec 1, 2026

## Overview
Tessent Shell 2026.1-p1 and Questa 2024.2 were set up on the MCECS cluster (deimos.ece.pdx.edu), licenses were verified, and a Tessent cell library for SKY130 was built. The tools were then validated on the **Siemens vendor example flat flow** (sample CPU design). This week's results are for the vendor example, not the Conv2D design.

## File Catalog
| Relative Path | Description | Proposal Item |
|---|---|---|
| ../testing_logs/run_insert_bscan_mbist.log | Vendor Stage 1 log: JTAG boundary scan and memory BIST insertion, pattern simulations 4/4 pass | Stage 1: tool validation |
| ../testing_logs/run_insert_occ_edt_lbist.log | Vendor Stage 2 log: OCC, EDT and LBIST insertion, 85 scan chains, 4/4 pass | Stage 1: tool validation |

## Results
| Item | Result |
|---|---|
| Tessent / Questa | Tessent 2026.1-p1 and Questa 2024.2 run on deimos |
| License server | mentor-lic.cecs.pdx.edu (1717), set through SALT_LICENSE_SERVER and MGLS_LICENSE_FILE in ~/.bashrc |
| SKY130 library | Built with libcomp, 0 errors, 2 udp_dlatch models black-boxed (the cause of a Week 5 issue) |
| Vendor Stage 1 | Boundary scan + MBIST, pattern simulations 4 of 4 pass |
| Vendor Stage 2 | OCC + EDT + LBIST, 85 chains, 4 of 4 pass |

## Commands Used
| Command | Meaning |
|---|---|
| source ~/.bashrc | load license variables and tool PATH |
| tessent -shell | start Tessent Shell |
| libcomp | convert the Verilog cell models into a Tessent library |
| vlib / vlog / vsim | Questa: create library, compile, simulate |

## Deviations
Tessent was not available on the default login machine (missing OS libraries); it runs on deimos.
