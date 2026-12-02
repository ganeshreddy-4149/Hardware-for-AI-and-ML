# Week 8 — Comparison and Final Report (Proposal Stage 5)

Student: Sai Ganesh Reddy Charian | Course: ECE 506 Project (3 credits), Portland State University | Instructor: Prof. Venkatesh Patil | Submitted: Dec 1, 2026

## Overview
Results from Weeks 1-7 were compared across the baseline, scan-only and EDT versions and documented in the final report.

## File Catalog
| Relative Path | Description | Proposal Item |
|---|---|---|
| ../ECE506_Final_Report.pdf | Final report: tools, flows, scripts, results tables, debug log, status | Stage 5: final report |
| ../README.md | Top-level summary, results and quick start | Documentation |
| ../week_N/README.md | Per-week file catalog, results and reproduction steps | Documentation |

## Comparison (stuck-at)
| | Scan (4 chains) | EDT (8 chains) |
|---|---|---|
| Test coverage | 99.93% | 98.87% / 99.57% |
| Patterns | 182 | 214 |
| Scan data | 69,540 bits | 14,625 bits (4.8x less) |
| Area vs baseline (48,012.30 um^2) | 50,537.22 (+5.26%) | 52,791.88 (+9.96%) |
