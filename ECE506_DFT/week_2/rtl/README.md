# Week 2 — RTL Audit (Proposal Stage 1)

Student: Sai Ganesh Reddy Charian | Course: ECE 506 Project (3 credits), Portland State University | Instructor: Prof. Venkatesh Patil | Submitted: Dec 1, 2026

## Overview
The Conv2D RTL was audited for scan readiness: clock domains, resets, and the need for test ports. The finished M4 RTL (top module `conv2d_top`, 378 flops) was used as the design under test.

## File Catalog
| Relative Path | Description | Proposal Item |
|---|---|---|
| rtl/conv2d_top_scan_ready.sv | Early Codefest-4 stub. Not used for any result (synthesizes to 39 cells / 12 flops: buffers never written, reset naming mismatch) | Stage 1: audit |

## Audit Findings (M4 RTL)
| Check | Finding |
|---|---|
| Clocks | One clock port, `clk` |
| Reset | Synchronous, active-high `rst` |
| Asynchronous resets | None (no `negedge` / `posedge rst` in the RTL) |
| RTL changes | None; the RTL was left untouched |
| Test ports | Added by Tessent at netlist level: `scan_en`, `ts_si[3:0]`, `ts_so[3:0]`; no `test_mode` port needed (single clock, synchronous reset) |
| Reset in test | Held inactive with `add_input_constraints rst -c0` |

## Commands Used
| Command | Meaning |
|---|---|
| grep -n "negedge\|posedge rst" file | search for async resets and non-standard clocking |
| sv2v | convert SystemVerilog to Verilog for Yosys |
| add_input_constraints rst -c0 | hold rst at logic 0 during test |

## Deviations from the Proposal
The proposal lists adding test ports to the RTL. Because the design already has a single clock and a synchronous reset, Tessent inserted `scan_en`, scan-in and scan-out ports into the gate-level netlist instead, keeping the verified M4 RTL unchanged.
