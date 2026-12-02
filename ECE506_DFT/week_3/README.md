# Week 3 — Synthesis and Scan Insertion (Proposal Stage 2)

Student: Sai Ganesh Reddy Charian | Course: ECE 506 Project (3 credits), Portland State University | Instructor: Prof. Venkatesh Patil | Submitted: Dec 1, 2026

## Overview
The M4 RTL was converted with sv2v and synthesized to SKY130 cells with Yosys, then Tessent replaced all 378 flip-flops with scan flip-flops and stitched them into 4 balanced chains. A gate-level shift test in Questa verified the chains.

## File Catalog
| Relative Path | Description | Proposal Item |
|---|---|---|
| rtl_m4/conv2d_top_m4_converted.v | M4 RTL after sv2v | Stage 2 input |
| synth_m4.ys, synth_m4b.ys | Yosys scripts (second adds dfflegalize so all flops map to dfxtp) | Stage 2: synthesis |
| synth/conv2d_top_m4_synth2.v | Synthesized pre-scan netlist (5,961 cells, 378 dfxtp_1) | Stage 2 |
| run_scan_m4h.do | Tessent scan insertion script (first version) | Stage 2: scan insertion |
| run_scan_m4i.do | Final scan insertion script; also writes the TSDB used by Week 6 ATPG | Stage 2 |
| synth/conv2d_top_scan.v, synth/conv2d_top_scan_i.v | Scan-inserted netlists | Stage 2 |
| tb_scan_shift.v | Gate-level scan shift testbench | Stage 2: verification |
| logs/scan_m4h.log, scan_m4i.log, synth_m4b.log, shift_sim.log | Tool logs | Stage 2 |
| reports/scan_cells.list | List of scan cells | Stage 2 |
| reports/area_conv2d_top_m4_synth2.txt, area_conv2d_top_scan_i.txt | Yosys liberty area reports | Stage 5 |
| ../library/sky130/sky130_scan.atpglib | Tessent library with scan-equivalent cells | Stage 2 |

## Results
| Item | Result |
|---|---|
| Scan flops | 378 of 378 flops converted dfxtp_1 -> sdfxtp_1 |
| Chains | 4 chains: 95 / 95 / 94 / 94 |
| Added by Tessent | 4 lock-up flops (dfrtn_1); ports scan_en, ts_si[3:0], ts_so[3:0] |
| Cells / area | 5,961 -> 5,969 cells; 48,012.30 -> 50,537.22 um^2 (+5.26%) |
| Shift test (Questa) | 822 comparisons, 0 errors: PASS |

## How to Reproduce
```
yosys -s synth_m4b.ys                                    # synthesis with SKY130 liberty
tessent -shell -log logs/scan_m4i.log -replace -dofile run_scan_m4i.do
# shift test: compile the scan netlist and tb_scan_shift.v with
#   +define+FUNCTIONAL +define+UNIT_DELAY=#1  and the SKY130 primitives.v / sky130_fd_sc_hd.v models
```

## Commands Used
| Command | Meaning |
|---|---|
| set_context dft -scan -no_rtl -design_id gate | gate-level DFT insertion context |
| read_cell_library x.atpglib | load cell models with scan information |
| add_clocks 0 clk / add_input_constraints rst -c0 | define the clock, hold reset inactive |
| add_scan_mode basic -chain_count 4 -lockup_cell_type flop | 4 chains, flop lock-up cells (the latch model is black-boxed) |
| analyze_scan_chains / insert_test_logic | find, then insert the scan chains |
| write_design -tsdb / -output_file f -replace | save the design database and the netlist |
| dfflegalize, dfflibmap, abc -liberty | Yosys: legal flop types, map flops, map logic |

## Notes
Tessent library: libcomp output carries no scan information, so a copy was edited to add scan equivalents (dfxtp <-> sdfxtp) and scan pin roles. Without dfflegalize, 304 of 378 flops mapped to enable flops (edfxtp) that have no scan equivalent.
