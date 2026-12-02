# Week 6 — Stuck-at ATPG (Proposal Stage 4)

Student: Sai Ganesh Reddy Charian | Course: ECE 506 Project (3 credits), Portland State University | Instructor: Prof. Venkatesh Patil | Submitted: Dec 1, 2026

## Overview
Stuck-at ATPG patterns were generated for the 4-chain scan design and for the EDT design, coverage reports were analysed, and the patterns were simulated in Questa.

## File Catalog
| Relative Path | Description | Proposal Item |
|---|---|---|
| atpg_load.do, atpg_stuck.do | Uncompressed scan ATPG (reads TSDB from week_3/run_scan_m4i.do) | Stage 4 |
| sim_patterns.sh | Questa simulation of the parallel stuck-at testbench | Stage 4 |
| atpg_edt.do | EDT ATPG, pattern writing and Tessent testbench simulations | Stage 4 |
| patterns/ | Uncompressed patterns: parallel and serial testbenches and helper files | Stage 4 |
| patterns_edt/ | EDT patterns: parallel and serial testbenches and helper files | Stage 4 |
| logs/atpg_stuck.log, atpg_edt.log, sim_patterns.log | ATPG and simulation logs | Stage 4 |

## Results
| Metric | Uncompressed scan | EDT |
|---|---|---|
| Chains | 4 (95/95/94/94) | 8 (48, 48, 47 x6) |
| Test patterns | 182 (183 scan loads) | 214 (219 simulated, 225 scan loads) |
| Test coverage | 99.93% | 98.87% total / 99.57% total relevant |
| Fault coverage | 99.62% | 98.53% / 99.23% |
| ATPG effectiveness | 99.93% | 99.76% |
| Faults | 44,286 | 45,540 total / 45,222 total relevant |
| Fault classes | DS 41,412; DI 2,705; UO 31; UU 10; TI 9; RE 119 | DS 41,262; DI 3,610; UC 10; UO 98; UU 18; TI 17; RE 119; TC 6; MPO 2; IJTAG 259 (excluded from relevant) |
| Aborted faults | 31 (atpg_abort) | 108 (89 atpg_abort + 19 edt_abort) |
| Scan data volume | 69,540 bits | 14,625 bits (4.8x less) |
| Shift cycles | 183 x 95 = 17,385 | 225 x 65 = 14,625 (about 16% fewer) |
| ATPG CPU time | 16.2 s | 22.2 s |
| Simulation | parallel testbench: no errors | parallel + serial: pass 2, fail 0 |

Reading the numbers: test coverage excludes untestable faults, fault coverage does not. The EDT log reports 15 collapsed faults (19 uncollapsed) whose tests could not be compressed (the 19 edt_abort faults) and suggests fewer scan chains; the abort limit was 300 and was not tuned.

## How to Reproduce
```
tessent -shell -log logs/atpg_stuck.log -replace -dofile atpg_stuck.do      # needs tsdb_outdir from week_3/run_scan_m4i.do
bash sim_patterns.sh                                                          # Questa, parallel patterns
tessent -shell -log logs/atpg_edt.log -replace -dofile atpg_edt.do          # needs tsdb_edt from week_5
```

## Commands Used
| Command | Meaning |
|---|---|
| set_context patterns -scan | ATPG context |
| set_current_mode stuck_test / edt_stuck; import_scan_mode | select the scan mode (basic or edt_mode) |
| add_processors localhost:4 | 4 parallel workers |
| create_patterns | run ATPG |
| report_statistics -detailed_analysis; report_scan_volume | coverage and data volume |
| write_patterns -verilog -parallel / -serial | write testbench patterns |
| create_pattern_spec; process_patterns_spec; run_testbench_simulations | simulate the patterns in Questa from Tessent |

## Deviations
The uncompressed serial testbench was written but not simulated; the parallel testbench was simulated with 0 errors. For uncompressed patterns the Tessent pattern specification needed ICL (not available for that netlist), so Questa was run directly (sim_patterns.sh).
