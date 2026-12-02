set_context dft -scan -no_rtl -design_id gate

read_cell_library ../library/sky130/sky130_scan.atpglib
read_verilog synth/conv2d_top_m4_synth2.v

set_tsdb_output_directory ./tsdb_outdir
set_current_design conv2d_top
set_design_level top

# Clock and reset (reset held inactive during test)
add_clocks 0 clk
add_input_constraints rst -c0

set_system_mode analysis

report_clocks
report_scan_segments

# 4 scan chains (378 flops, about 95 per chain)
add_scan_mode basic -chain_count 4 -lockup_cell_type flop -si_lockup_cell_type flop -so_lockup_cell_type flop

analyze_scan_chains
report_scan_chains

insert_test_logic -verbose

report_scan_chains
report_scan_cells > reports/scan_cells.list

write_design -tsdb -verbose
write_design -output_file synth/conv2d_top_scan_i.v -replace
exit
