set_context dft -no_rtl -design_id gate
read_cell_library ../library/sky130/sky130_scan.atpglib
read_verilog synth/conv2d_top_m4_synth2.v
set_tsdb_output_directory ./tsdb_edt
set_current_design conv2d_top
set_design_level physical_block
add_clocks clk -period 10ns
add_input_constraints rst -c0
set_dft_specification_requirements -logic_test on
set_system_mode analysis
set spec [create_dft_specification -sri_sib_list edt]
read_config_data -in $spec -from_string {EDT { ijtag_host_interface : Sib(edt); Controller (c1) { scan_chain_count : 8; longest_chain_range : 40, 60; input_channel_count : 1; output_channel_count : 1; } } }
catch {set_config_value use_rtl_cells on -in $spec} m1
puts "TRY_TOP: $m1"
catch {set_config_value use_rtl_cells on -in $spec/RtlCells} m2
puts "TRY_RTLCELLS: $m2"
catch {set_config_value use_rtl_cells on -in $spec/EDT} m3
puts "TRY_EDT: $m3"
report_config_data $spec
process_dft_specification
extract_icl
exit -force
