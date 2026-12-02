//
// Verilog format test patterns produced by Tessent Shell 2026.1-p1
// Filename        : patterns_edt/conv2d_edt_stuck_parallel.v
// Scan operation  : PARALLEL
// Idstamp         : 2026.1-p1:f61e:715c:214:d788
// Fault           : STUCK
// Coverage        : 98.87(TC) 98.53(FC)
// Date            : Mon Nov 30 23:00:20 2026
//
// Begin_Verify_Section 
//   format            = Verilog 
//   top_module_name   = conv2d_top_conv2d_edt_stuck_parallel_v_ctl 
//   serial_flag       = OFF 
//   test_set_type     = EDT_SCAN_TEST 
//   test_set_source   = SCAN_ATPG 
//   pad_value         = 0 
//   pattern_begin     = 0 
//   pattern_end       = 213 
//   one_setup         = ON 
//   no_initialization = ON 
//   pattern_checksum  = 543591 
//   edt_external      = OFF 
// End_Verify_Section 
(* tessent_dut_module_name = "conv2d_top" *)

`define SIM_INSTANCE_NAME conv2d_top_inst


`timescale 1ns / 1ns

module conv2d_top_conv2d_edt_stuck_parallel_v_ctl;

integer     _write_DIAG_file;
integer     _DIAG_file_header;
integer     _diag_file;
integer     _diag_chain_header;
integer     _diag_scan_header;
integer     _last_fail_pattern;
integer     _fail_pattern_cnt;
integer     _write_MASK_file;
integer     _MASK_file_header;
integer     _mask_file;
integer     _par_shift_cnt;
integer     _chain_test_;
integer     _compare_fail;
integer     _bit_count;
integer     _report_bit_cnt;
integer     _miscompare_limit;
integer     _found_fail;
integer     _found_fail_per_cycle;
integer     _allow_bad_message_index;
reg[44:0]    _found_fail_obus;
integer     _end_vec_file_ok;
integer     _cycle_count, _save_cycle_count;
integer     _pattern_count, _repeat_count_nest[0:8], _repeat_count, _message_index;
integer     _index, _scan_index, _file_cnt, _max_index, _vec_pat_count, _save_index[0:8];
integer     _repeat_depth;
integer     _file_check;
integer     _run_testsetup;
integer     _in_testsetup;
integer     _start_pat;
integer     _end_pat;
integer     _end_after_setup;
integer     _no_setup;
integer     _save_state;
integer     _restart_state;
integer     _in_restart;
integer     _override_cfg;
integer     _in_range;
integer     _do_compare;
integer     _in_chaintest;
integer     _pat_num;
integer     _skipped_patterns;
integer     _end_simulation;
integer     _config_file;
integer     _fstat;
integer     _max_file_cnt;
reg[256*8:1] _vec_file_name;
reg[256*8:1] _cfg_file_name;
reg[116:0]    _ibus;
reg[44:0]    _exp_obus, _msk_obus;
wire[44:0]   _sim_obus;
reg[2:0]    _pat_type;
reg         _tp_num;
reg         mgcdft_save_signal, mgcdft_restart_signal;
reg[215:0]   mem_vect;
reg[215:0]   vect;

wire clk, rst, \s_axil_awaddr[0] , \s_axil_awaddr[1] , \s_axil_awaddr[2] , 
     \s_axil_awaddr[3] , \s_axil_awaddr[4] , \s_axil_awaddr[5] , \s_axil_awaddr[6] , 
     \s_axil_awaddr[7] , \s_axil_awaddr[8] , \s_axil_awaddr[9] , \s_axil_awaddr[10] , 
     \s_axil_awaddr[11] , \s_axil_awaddr[12] , \s_axil_awaddr[13] , 
     \s_axil_awaddr[14] , \s_axil_awaddr[15] , \s_axil_awaddr[16] , 
     \s_axil_awaddr[17] , \s_axil_awaddr[18] , \s_axil_awaddr[19] , 
     \s_axil_awaddr[20] , \s_axil_awaddr[21] , \s_axil_awaddr[22] , 
     \s_axil_awaddr[23] , \s_axil_awaddr[24] , \s_axil_awaddr[25] , 
     \s_axil_awaddr[26] , \s_axil_awaddr[27] , \s_axil_awaddr[28] , 
     \s_axil_awaddr[29] , \s_axil_awaddr[30] , \s_axil_awaddr[31] , 
     s_axil_awvalid, \s_axil_wdata[0] , \s_axil_wdata[1] , \s_axil_wdata[2] , 
     \s_axil_wdata[3] , \s_axil_wdata[4] , \s_axil_wdata[5] , \s_axil_wdata[6] , 
     \s_axil_wdata[7] , \s_axil_wdata[8] , \s_axil_wdata[9] , \s_axil_wdata[10] , 
     \s_axil_wdata[11] , \s_axil_wdata[12] , \s_axil_wdata[13] , \s_axil_wdata[14] , 
     \s_axil_wdata[15] , \s_axil_wdata[16] , \s_axil_wdata[17] , \s_axil_wdata[18] , 
     \s_axil_wdata[19] , \s_axil_wdata[20] , \s_axil_wdata[21] , \s_axil_wdata[22] , 
     \s_axil_wdata[23] , \s_axil_wdata[24] , \s_axil_wdata[25] , \s_axil_wdata[26] , 
     \s_axil_wdata[27] , \s_axil_wdata[28] , \s_axil_wdata[29] , \s_axil_wdata[30] , 
     \s_axil_wdata[31] , \s_axil_wstrb[0] , \s_axil_wstrb[1] , \s_axil_wstrb[2] , 
     \s_axil_wstrb[3] , s_axil_wvalid, s_axil_bready, \s_axil_araddr[0] , 
     \s_axil_araddr[1] , \s_axil_araddr[2] , \s_axil_araddr[3] , \s_axil_araddr[4] , 
     \s_axil_araddr[5] , \s_axil_araddr[6] , \s_axil_araddr[7] , \s_axil_araddr[8] , 
     \s_axil_araddr[9] , \s_axil_araddr[10] , \s_axil_araddr[11] , 
     \s_axil_araddr[12] , \s_axil_araddr[13] , \s_axil_araddr[14] , 
     \s_axil_araddr[15] , \s_axil_araddr[16] , \s_axil_araddr[17] , 
     \s_axil_araddr[18] , \s_axil_araddr[19] , \s_axil_araddr[20] , 
     \s_axil_araddr[21] , \s_axil_araddr[22] , \s_axil_araddr[23] , 
     \s_axil_araddr[24] , \s_axil_araddr[25] , \s_axil_araddr[26] , 
     \s_axil_araddr[27] , \s_axil_araddr[28] , \s_axil_araddr[29] , 
     \s_axil_araddr[30] , \s_axil_araddr[31] , s_axil_arvalid, s_axil_rready, 
     ijtag_tck, ijtag_reset, ijtag_ce, ijtag_se, ijtag_ue, ijtag_sel, 
     ijtag_si, edt_update, \conv2d_top_gate_controller_c1_edt_channels_in[0] , 
     edt_clock, scan_en, s_axil_awready, s_axil_wready, \s_axil_bresp[0] , 
     \s_axil_bresp[1] , s_axil_bvalid, s_axil_arready, \s_axil_rdata[0] , 
     \s_axil_rdata[1] , \s_axil_rdata[2] , \s_axil_rdata[3] , \s_axil_rdata[4] , 
     \s_axil_rdata[5] , \s_axil_rdata[6] , \s_axil_rdata[7] , \s_axil_rdata[8] , 
     \s_axil_rdata[9] , \s_axil_rdata[10] , \s_axil_rdata[11] , \s_axil_rdata[12] , 
     \s_axil_rdata[13] , \s_axil_rdata[14] , \s_axil_rdata[15] , \s_axil_rdata[16] , 
     \s_axil_rdata[17] , \s_axil_rdata[18] , \s_axil_rdata[19] , \s_axil_rdata[20] , 
     \s_axil_rdata[21] , \s_axil_rdata[22] , \s_axil_rdata[23] , \s_axil_rdata[24] , 
     \s_axil_rdata[25] , \s_axil_rdata[26] , \s_axil_rdata[27] , \s_axil_rdata[28] , 
     \s_axil_rdata[29] , \s_axil_rdata[30] , \s_axil_rdata[31] , \s_axil_rresp[0] , 
     \s_axil_rresp[1] , s_axil_rvalid, done, busy, ijtag_so, \conv2d_top_gate_controller_c1_edt_channels_out[0] ;

event       before_finish;
assign clk = _ibus[116];
assign rst = 1'b0;
assign \s_axil_awaddr[0]  = _ibus[115];
assign \s_axil_awaddr[1]  = _ibus[114];
assign \s_axil_awaddr[2]  = _ibus[113];
assign \s_axil_awaddr[3]  = _ibus[112];
assign \s_axil_awaddr[4]  = _ibus[111];
assign \s_axil_awaddr[5]  = _ibus[110];
assign \s_axil_awaddr[6]  = _ibus[109];
assign \s_axil_awaddr[7]  = _ibus[108];
assign \s_axil_awaddr[8]  = _ibus[107];
assign \s_axil_awaddr[9]  = _ibus[106];
assign \s_axil_awaddr[10]  = _ibus[105];
assign \s_axil_awaddr[11]  = _ibus[104];
assign \s_axil_awaddr[12]  = _ibus[103];
assign \s_axil_awaddr[13]  = _ibus[102];
assign \s_axil_awaddr[14]  = _ibus[101];
assign \s_axil_awaddr[15]  = _ibus[100];
assign \s_axil_awaddr[16]  = _ibus[99];
assign \s_axil_awaddr[17]  = _ibus[98];
assign \s_axil_awaddr[18]  = _ibus[97];
assign \s_axil_awaddr[19]  = _ibus[96];
assign \s_axil_awaddr[20]  = _ibus[95];
assign \s_axil_awaddr[21]  = _ibus[94];
assign \s_axil_awaddr[22]  = _ibus[93];
assign \s_axil_awaddr[23]  = _ibus[92];
assign \s_axil_awaddr[24]  = _ibus[91];
assign \s_axil_awaddr[25]  = _ibus[90];
assign \s_axil_awaddr[26]  = _ibus[89];
assign \s_axil_awaddr[27]  = _ibus[88];
assign \s_axil_awaddr[28]  = _ibus[87];
assign \s_axil_awaddr[29]  = _ibus[86];
assign \s_axil_awaddr[30]  = _ibus[85];
assign \s_axil_awaddr[31]  = _ibus[84];
assign s_axil_awvalid = _ibus[83];
assign \s_axil_wdata[0]  = _ibus[82];
assign \s_axil_wdata[1]  = _ibus[81];
assign \s_axil_wdata[2]  = _ibus[80];
assign \s_axil_wdata[3]  = _ibus[79];
assign \s_axil_wdata[4]  = _ibus[78];
assign \s_axil_wdata[5]  = _ibus[77];
assign \s_axil_wdata[6]  = _ibus[76];
assign \s_axil_wdata[7]  = _ibus[75];
assign \s_axil_wdata[8]  = _ibus[74];
assign \s_axil_wdata[9]  = _ibus[73];
assign \s_axil_wdata[10]  = _ibus[72];
assign \s_axil_wdata[11]  = _ibus[71];
assign \s_axil_wdata[12]  = _ibus[70];
assign \s_axil_wdata[13]  = _ibus[69];
assign \s_axil_wdata[14]  = _ibus[68];
assign \s_axil_wdata[15]  = _ibus[67];
assign \s_axil_wdata[16]  = _ibus[66];
assign \s_axil_wdata[17]  = _ibus[65];
assign \s_axil_wdata[18]  = _ibus[64];
assign \s_axil_wdata[19]  = _ibus[63];
assign \s_axil_wdata[20]  = _ibus[62];
assign \s_axil_wdata[21]  = _ibus[61];
assign \s_axil_wdata[22]  = _ibus[60];
assign \s_axil_wdata[23]  = _ibus[59];
assign \s_axil_wdata[24]  = _ibus[58];
assign \s_axil_wdata[25]  = _ibus[57];
assign \s_axil_wdata[26]  = _ibus[56];
assign \s_axil_wdata[27]  = _ibus[55];
assign \s_axil_wdata[28]  = _ibus[54];
assign \s_axil_wdata[29]  = _ibus[53];
assign \s_axil_wdata[30]  = _ibus[52];
assign \s_axil_wdata[31]  = _ibus[51];
assign \s_axil_wstrb[0]  = _ibus[50];
assign \s_axil_wstrb[1]  = _ibus[49];
assign \s_axil_wstrb[2]  = _ibus[48];
assign \s_axil_wstrb[3]  = _ibus[47];
assign s_axil_wvalid = _ibus[46];
assign s_axil_bready = _ibus[45];
assign \s_axil_araddr[0]  = _ibus[44];
assign \s_axil_araddr[1]  = _ibus[43];
assign \s_axil_araddr[2]  = _ibus[42];
assign \s_axil_araddr[3]  = _ibus[41];
assign \s_axil_araddr[4]  = _ibus[40];
assign \s_axil_araddr[5]  = _ibus[39];
assign \s_axil_araddr[6]  = _ibus[38];
assign \s_axil_araddr[7]  = _ibus[37];
assign \s_axil_araddr[8]  = _ibus[36];
assign \s_axil_araddr[9]  = _ibus[35];
assign \s_axil_araddr[10]  = _ibus[34];
assign \s_axil_araddr[11]  = _ibus[33];
assign \s_axil_araddr[12]  = _ibus[32];
assign \s_axil_araddr[13]  = _ibus[31];
assign \s_axil_araddr[14]  = _ibus[30];
assign \s_axil_araddr[15]  = _ibus[29];
assign \s_axil_araddr[16]  = _ibus[28];
assign \s_axil_araddr[17]  = _ibus[27];
assign \s_axil_araddr[18]  = _ibus[26];
assign \s_axil_araddr[19]  = _ibus[25];
assign \s_axil_araddr[20]  = _ibus[24];
assign \s_axil_araddr[21]  = _ibus[23];
assign \s_axil_araddr[22]  = _ibus[22];
assign \s_axil_araddr[23]  = _ibus[21];
assign \s_axil_araddr[24]  = _ibus[20];
assign \s_axil_araddr[25]  = _ibus[19];
assign \s_axil_araddr[26]  = _ibus[18];
assign \s_axil_araddr[27]  = _ibus[17];
assign \s_axil_araddr[28]  = _ibus[16];
assign \s_axil_araddr[29]  = _ibus[15];
assign \s_axil_araddr[30]  = _ibus[14];
assign \s_axil_araddr[31]  = _ibus[13];
assign s_axil_arvalid = _ibus[12];
assign s_axil_rready = _ibus[11];
assign ijtag_tck = _ibus[10];
assign ijtag_reset = _ibus[9];
assign ijtag_ce = _ibus[8];
assign ijtag_se = _ibus[7];
assign ijtag_ue = _ibus[6];
assign ijtag_sel = _ibus[5];
assign ijtag_si = _ibus[4];
assign edt_update = _ibus[3];
assign \conv2d_top_gate_controller_c1_edt_channels_in[0]  = _ibus[2];
assign edt_clock = _ibus[1];
assign scan_en = _ibus[0];

assign _sim_obus[44] = s_axil_awready;
assign _sim_obus[43] = s_axil_wready;
assign _sim_obus[42] = \s_axil_bresp[0] ;
assign _sim_obus[41] = \s_axil_bresp[1] ;
assign _sim_obus[40] = s_axil_bvalid;
assign _sim_obus[39] = s_axil_arready;
assign _sim_obus[38] = \s_axil_rdata[0] ;
assign _sim_obus[37] = \s_axil_rdata[1] ;
assign _sim_obus[36] = \s_axil_rdata[2] ;
assign _sim_obus[35] = \s_axil_rdata[3] ;
assign _sim_obus[34] = \s_axil_rdata[4] ;
assign _sim_obus[33] = \s_axil_rdata[5] ;
assign _sim_obus[32] = \s_axil_rdata[6] ;
assign _sim_obus[31] = \s_axil_rdata[7] ;
assign _sim_obus[30] = \s_axil_rdata[8] ;
assign _sim_obus[29] = \s_axil_rdata[9] ;
assign _sim_obus[28] = \s_axil_rdata[10] ;
assign _sim_obus[27] = \s_axil_rdata[11] ;
assign _sim_obus[26] = \s_axil_rdata[12] ;
assign _sim_obus[25] = \s_axil_rdata[13] ;
assign _sim_obus[24] = \s_axil_rdata[14] ;
assign _sim_obus[23] = \s_axil_rdata[15] ;
assign _sim_obus[22] = \s_axil_rdata[16] ;
assign _sim_obus[21] = \s_axil_rdata[17] ;
assign _sim_obus[20] = \s_axil_rdata[18] ;
assign _sim_obus[19] = \s_axil_rdata[19] ;
assign _sim_obus[18] = \s_axil_rdata[20] ;
assign _sim_obus[17] = \s_axil_rdata[21] ;
assign _sim_obus[16] = \s_axil_rdata[22] ;
assign _sim_obus[15] = \s_axil_rdata[23] ;
assign _sim_obus[14] = \s_axil_rdata[24] ;
assign _sim_obus[13] = \s_axil_rdata[25] ;
assign _sim_obus[12] = \s_axil_rdata[26] ;
assign _sim_obus[11] = \s_axil_rdata[27] ;
assign _sim_obus[10] = \s_axil_rdata[28] ;
assign _sim_obus[9] = \s_axil_rdata[29] ;
assign _sim_obus[8] = \s_axil_rdata[30] ;
assign _sim_obus[7] = \s_axil_rdata[31] ;
assign _sim_obus[6] = \s_axil_rresp[0] ;
assign _sim_obus[5] = \s_axil_rresp[1] ;
assign _sim_obus[4] = s_axil_rvalid;
assign _sim_obus[3] = done;
assign _sim_obus[2] = busy;
assign _sim_obus[1] = ijtag_so;
assign _sim_obus[0] = \conv2d_top_gate_controller_c1_edt_channels_out[0] ;

// Change Path Variables & Get Argument 
integer      _change_path; 
integer      _change_out_path; 
reg[512*8:1]  _new_path; 
reg[512*8:1]  _new_out_path; 
reg[512*8:1]  _new_filename; 
reg[512*8:1]  _vcd_dump_file_name; 
reg[512*8:1]  _utvcd_dump_file_name; 
reg[512*8:1]  _fsdb_dump_file_name; 
reg[512*8:1]  _qwave_dump_file_name; 
reg[512*8:1]  _tmp_filename; 
initial begin 
  _change_path = 0; 
  _change_out_path = 0; 
  if ($value$plusargs("NEWPATH=%s", _new_path)) begin 
    $display("Found New Path %0s\n", _new_path); 
    _change_path = 1; 
  end 
  if ($value$plusargs("NEWOUTPATH=%s", _new_out_path)) begin 
    $display("Found New Out Path %0s\n", _new_out_path); 
    _change_out_path = 1; 
  end 

`ifdef VCD
    $sformat(_vcd_dump_file_name, "conv2d_edt_stuck_parallel.v.dump");
    if(_change_out_path) begin 
      $sformat(_vcd_dump_file_name, "%0s/%0s", _new_out_path, _vcd_dump_file_name);
    end
    $dumpfile(_vcd_dump_file_name);
    $dumpvars;
`endif

`ifdef UTVCD
    $sformat(_utvcd_dump_file_name, "conv2d_edt_stuck_parallel.v.dump");
    if(_change_out_path) begin 
      $sformat(_utvcd_dump_file_name, "%0s/%0s", _new_out_path, _utvcd_dump_file_name);
    end
    $dumpfile(_utvcd_dump_file_name);
    $vtDump;
    $dumpvars;
`endif

`ifdef debussy
    $sformat(_fsdb_dump_file_name, "conv2d_edt_stuck_parallel.v.fsdb");
    if(_change_out_path) begin 
      $sformat(_fsdb_dump_file_name, "%0s/%0s", _new_out_path, _fsdb_dump_file_name);
    end
    $fsdbDumpfile(_fsdb_dump_file_name);
    $fsdbDumpvars;
`endif

`ifdef QWAVE
    $sformat(_qwave_dump_file_name, "conv2d_edt_stuck_parallel.v.qwave.db");
    if(_change_out_path) begin 
      $sformat(_qwave_dump_file_name, "%0s/%0s", _new_out_path, _qwave_dump_file_name);
    end
    $qwavedb_dumpvars_filename(_qwave_dump_file_name);
    $qwavedb_dumpvars;
`endif
end 

reg /* sparse */[407:0] _nam_obus[44:0];
initial begin 
   if(_change_path) begin 
     $sformat(_new_filename,"%0s/conv2d_edt_stuck_parallel.v.po.name",_new_path); 
     $display("Loading %0s\n", _new_filename ); 
     $readmemh(_new_filename,_nam_obus,44,0); 
   end 
   else begin
     $display("Loading conv2d_edt_stuck_parallel.v.po.name");
     $readmemh("conv2d_edt_stuck_parallel.v.po.name",_nam_obus,44,0);
   end 
end 


// Declare Wires for tracking Vector Type
reg[3:0] _MGCDFT_VECTYPE ;
reg[160:0] _procedure_string ;
reg mgcdft_test_setup, mgcdft_load_unload, mgcdft_shift,
     mgcdft_single_shift, mgcdft_shift_extra, 
     mgcdft_shadow_control, mgcdft_master_observe,
     mgcdft_shadow_observe, mgcdft_skew_load, 
     mgcdft_seq_transparent, mgcdft_launch_capture,
     mgcdft_clock_proc, mgcdft_test_end, mgcdft_unknown; 

event       set_vector_type;
always @(_MGCDFT_VECTYPE) begin
  assign mgcdft_test_setup      = 1'b0;
  assign mgcdft_load_unload     = 1'b0;
  assign mgcdft_shift           = 1'b0;
  assign mgcdft_single_shift    = 1'b0;
  assign mgcdft_shift_extra     = 1'b0;
  assign mgcdft_shadow_control  = 1'b0;
  assign mgcdft_master_observe  = 1'b0;
  assign mgcdft_shadow_observe  = 1'b0;
  assign mgcdft_skew_load       = 1'b0;
  assign mgcdft_seq_transparent = 1'b0;
  assign mgcdft_launch_capture  = 1'b0;
  assign mgcdft_clock_proc      = 1'b0;
  assign mgcdft_test_end        = 1'b0;
  assign mgcdft_unknown         = 1'b0;
  case (_MGCDFT_VECTYPE)
    4'b0001: begin
               assign mgcdft_test_setup      = 1'b1;
               _procedure_string = "TEST_SETUP";
             end
    4'b0010: begin
               assign mgcdft_load_unload     = 1'b1;
               _procedure_string = "LOAD";
             end
    4'b0011: begin
               assign mgcdft_shift           = 1'b1;
               _procedure_string = "SHIFT";
             end
    4'b0100: begin
               assign mgcdft_single_shift    = 1'b1;
               _procedure_string = "SINGLE_SHIFT";
             end
    4'b0101: begin
               assign mgcdft_shift_extra     = 1'b1;
               _procedure_string = "SHIFT_EXTRA";
             end
    4'b0110: begin
               assign mgcdft_shadow_control  = 1'b1;
               _procedure_string = "SHADOW_CONTROL";
             end
    4'b0111: begin
               assign mgcdft_master_observe  = 1'b1;
               _procedure_string = "MASTER_OBSERVE";
             end
    4'b1000: begin
               assign mgcdft_shadow_observe  = 1'b1;
               _procedure_string = "SHADOW_OBSERVE";
             end
    4'b1001: begin
               assign mgcdft_skew_load       = 1'b1;
               _procedure_string = "SKEW_LOAD";
             end
    4'b1010: begin
               assign mgcdft_seq_transparent = 1'b1;
               _procedure_string = "SEQ_TRANSPARENT";
             end
    4'b1011: begin
               assign mgcdft_launch_capture  = 1'b1;
               _procedure_string = "LAUNCH_CAPTURE";
             end
    4'b1101: begin
               assign mgcdft_clock_proc      = 1'b1;
               _procedure_string = "CLOCK_PROC";
             end
    4'b1111: begin
               assign mgcdft_test_end        = 1'b1;
               _procedure_string = "TEST_END";
             end
    4'b0000: begin
               assign mgcdft_unknown         = 1'b1;
               _procedure_string = "UNKNOWN";
             end
    default: begin
               assign mgcdft_unknown         = 1'b1;
               _procedure_string = "UNKNOWN";
             end
  endcase
end

event       compare_exp_sim_obus;
always @(compare_exp_sim_obus) begin
 _found_fail = 0;
 if (_do_compare) begin
  if (_exp_obus !== _sim_obus) begin
     for(_bit_count = 0;
         ((_bit_count < 45)&&(_found_fail==0));
          _bit_count =_bit_count +1) begin
        if ((_msk_obus[_bit_count] === 1'b1) &&
            (_exp_obus[_bit_count] !== _sim_obus[_bit_count])) begin
           _found_fail = 1;
           _found_fail_per_cycle = 1;
           _found_fail_obus[_bit_count] = 1'b1;
        end
     end
  end
  if (_found_fail == 1) begin
    $write($realtime, "ns: Simulated response %b pattern %d cycle %d\n",_sim_obus,_pattern_count,_cycle_count);
    $write($realtime, "ns: Expected  response %b pattern %d cycle %d\n",_exp_obus,_pattern_count,_cycle_count);
     for(_bit_count = 0;
         ((_bit_count < 45)&&((_miscompare_limit==0)||(_compare_fail<=_miscompare_limit)));
          _bit_count =_bit_count +1) begin
      if ((_msk_obus[_bit_count] === 1'b1) &&
          (_exp_obus[_bit_count] !== _sim_obus[_bit_count])) begin
        _found_fail_obus[_bit_count] = 1'b1;
        $write($realtime, "ns: Mismatch at pin %d name %s, Simulated %b, Expected %b\n",_bit_count,_nam_obus[_bit_count],_sim_obus[_bit_count],_exp_obus[_bit_count]);
        if (_write_DIAG_file == 1) begin
          if (_DIAG_file_header == 0) begin
            if ((_start_pat > -1) && (_end_pat > -1)) begin
              $sformat(_tmp_filename, "conv2d_edt_stuck_parallel.v_%0d_%0d.fail",
                       _start_pat, _end_pat);
            end
            else if (_start_pat > -1) begin
              $sformat(_tmp_filename, "conv2d_edt_stuck_parallel.v_%0d.fail",
                       _start_pat);
            end
            else if (_end_pat > -1) begin
              $sformat(_tmp_filename, "conv2d_edt_stuck_parallel.v__%0d.fail",
                       _end_pat);
            end
            else begin
              $sformat(_tmp_filename, "conv2d_edt_stuck_parallel.v.fail");
            end
            if(_change_out_path) begin 
              $sformat(_tmp_filename, "%0s/%0s", _new_out_path, _tmp_filename);
            end
            _diag_file = $fopen(_tmp_filename);
            if (_diag_file == 0) begin
              $display("ERROR: Couldn't open .fail file %0s, simulation aborted\n", _tmp_filename);
              ->before_finish;
              #0;
              $finish;
            end
            if(_change_out_path) begin 
              $fwrite(_diag_file, "// This File is simulation generated (%0s/conv2d_edt_stuck_parallel.v)\n", _new_out_path);
            end
            else begin
              $fwrite(_diag_file, "// This File is simulation generated (conv2d_edt_stuck_parallel.v)\n");
            end
            $fwrite(_diag_file, "//format pattern\n");
            $fwrite(_diag_file, "//failure_buffer_limit_reached none\n");
            $fwrite(_diag_file, "//data_reference cell\n");
            $fwrite(_diag_file, "//pattern_id      chain/PO_name   cell_number   expected_value   simulated_value\n\n");
            _DIAG_file_header = 1;
          end
          if ((_chain_test_)&&(_diag_chain_header!=1)) begin
            $fwrite(_diag_file, "chain_test\n");
            _diag_chain_header = 1;
          end
          if ((_chain_test_!=1)&&(_diag_scan_header!=1)) begin
            $fwrite(_diag_file, "scan_test\n");
            _diag_scan_header = 1;
          end
          if ((_pattern_count == _last_fail_pattern) && (_pattern_count == 0)) begin
             _fail_pattern_cnt = 1; 
          end
          if (_pattern_count > _last_fail_pattern) begin 
             _fail_pattern_cnt = _fail_pattern_cnt + 1;
             _last_fail_pattern = _pattern_count;
          end

          $fwrite(_diag_file, "%d  %s ", _pattern_count, _nam_obus[_bit_count]);
          case ( _exp_obus[_bit_count] )
            1'b1: begin
                    $fwrite(_diag_file, "            H"); 
                  end
            1'b0: begin
                    $fwrite(_diag_file, "            L"); 
                  end
            1'bZ: begin
                    $fwrite(_diag_file, "            Z"); 
                  end
          endcase
          case ( _sim_obus[_bit_count] )
            1'b1: begin
                    $fwrite(_diag_file, " H  // PO\n"); 
                  end
            1'b0: begin
                    $fwrite(_diag_file, " L  // PO\n"); 
                  end
            1'bZ: begin
                    $fwrite(_diag_file, " Z  // PO\n"); 
                  end
            1'bX: begin
                    $fwrite(_diag_file, " X  // PO\n"); 
                  end
          endcase
        end // EndIf _write_DIAG_file
        if (_write_MASK_file == 1) begin
          if (_MASK_file_header == 0) begin
            if ((_start_pat > -1) && (_end_pat > -1)) begin
              $sformat(_tmp_filename, "conv2d_edt_stuck_parallel.v_%0d_%0d.mask",
                       _start_pat, _end_pat);
            end
            else if (_start_pat > -1) begin
              $sformat(_tmp_filename, "conv2d_edt_stuck_parallel.v_%0d.mask",
                       _start_pat);
            end
            else if (_end_pat > -1) begin
              $sformat(_tmp_filename, "conv2d_edt_stuck_parallel.v__%0d.mask",
                       _end_pat);
            end
            else begin
              $sformat(_tmp_filename, "conv2d_edt_stuck_parallel.v.mask");
            end
            if(_change_out_path) begin 
              $sformat(_tmp_filename, "%0s/%0s", _new_out_path, _tmp_filename);
            end
            _mask_file = $fopen(_tmp_filename);
            if (_mask_file == 0) begin
              $display("ERROR: Couldn't open .mask file %0s, simulation aborted\n", _tmp_filename);
              ->before_finish;
              #0;
              $finish;
            end
            $fwrite(_mask_file, "%s\n%s\n", "type mask", "");
            _MASK_file_header = 1;
          end
          if (_chain_test_ == 0) begin
            $fwrite(_mask_file, "%d %s\n", _pattern_count,_nam_obus[_bit_count]);
          end
          if (_chain_test_ == 1) begin
            $fwrite(_mask_file, "// %d %s\n", _pattern_count,_nam_obus[_bit_count]);
          end
        end
      end
    end
    _compare_fail = _compare_fail + 1;
  end
 end // if _do_compare
end

reg[47:0]    _exp_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sobus, _msk_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sobus, _frc_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sibus;
wire[47:0]   _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sobus;

event  force_frc_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sibus;
always @(force_frc_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sibus) begin
force  {conv2d_top_inst._11213_.SCD , conv2d_top_inst._11212_.SCD , conv2d_top_inst._11211_.SCD , 
     conv2d_top_inst._11210_.SCD , conv2d_top_inst._11209_.SCD , conv2d_top_inst._11208_.SCD , 
     conv2d_top_inst._11207_.SCD , conv2d_top_inst._11206_.SCD , conv2d_top_inst._11205_.SCD , 
     conv2d_top_inst._11204_.SCD , conv2d_top_inst._11203_.SCD , conv2d_top_inst._11202_.SCD , 
     conv2d_top_inst._11201_.SCD , conv2d_top_inst._11200_.SCD , conv2d_top_inst._11199_.SCD , 
     conv2d_top_inst._11198_.SCD , conv2d_top_inst._11197_.SCD , conv2d_top_inst._11196_.SCD , 
     conv2d_top_inst._11195_.SCD , conv2d_top_inst._11194_.SCD , conv2d_top_inst._11193_.SCD , 
     conv2d_top_inst._11192_.SCD , conv2d_top_inst._11191_.SCD , conv2d_top_inst._11190_.SCD , 
     conv2d_top_inst._11189_.SCD , conv2d_top_inst._11188_.SCD , conv2d_top_inst._11187_.SCD , 
     conv2d_top_inst._11186_.SCD , conv2d_top_inst._11185_.SCD , conv2d_top_inst._11184_.SCD , 
     conv2d_top_inst._11183_.SCD , conv2d_top_inst._11182_.SCD , conv2d_top_inst._11181_.SCD , 
     conv2d_top_inst._11180_.SCD , conv2d_top_inst._11179_.SCD , conv2d_top_inst._11178_.SCD , 
     conv2d_top_inst._11177_.SCD , conv2d_top_inst._11176_.SCD , conv2d_top_inst._11175_.SCD , 
     conv2d_top_inst._11174_.SCD , conv2d_top_inst._11173_.SCD , conv2d_top_inst._11172_.SCD , 
     conv2d_top_inst._11171_.SCD , conv2d_top_inst._11170_.SCD , conv2d_top_inst._11169_.SCD , 
     conv2d_top_inst._11168_.SCD , conv2d_top_inst._11167_.SCD , conv2d_top_inst._11166_.SCD  } = _frc_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sibus[47:0];
end


event release_frc_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sibus;
always @(release_frc_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sibus) begin
release  {conv2d_top_inst._11213_.SCD , conv2d_top_inst._11212_.SCD , 
     conv2d_top_inst._11211_.SCD , conv2d_top_inst._11210_.SCD , conv2d_top_inst._11209_.SCD , 
     conv2d_top_inst._11208_.SCD , conv2d_top_inst._11207_.SCD , conv2d_top_inst._11206_.SCD , 
     conv2d_top_inst._11205_.SCD , conv2d_top_inst._11204_.SCD , conv2d_top_inst._11203_.SCD , 
     conv2d_top_inst._11202_.SCD , conv2d_top_inst._11201_.SCD , conv2d_top_inst._11200_.SCD , 
     conv2d_top_inst._11199_.SCD , conv2d_top_inst._11198_.SCD , conv2d_top_inst._11197_.SCD , 
     conv2d_top_inst._11196_.SCD , conv2d_top_inst._11195_.SCD , conv2d_top_inst._11194_.SCD , 
     conv2d_top_inst._11193_.SCD , conv2d_top_inst._11192_.SCD , conv2d_top_inst._11191_.SCD , 
     conv2d_top_inst._11190_.SCD , conv2d_top_inst._11189_.SCD , conv2d_top_inst._11188_.SCD , 
     conv2d_top_inst._11187_.SCD , conv2d_top_inst._11186_.SCD , conv2d_top_inst._11185_.SCD , 
     conv2d_top_inst._11184_.SCD , conv2d_top_inst._11183_.SCD , conv2d_top_inst._11182_.SCD , 
     conv2d_top_inst._11181_.SCD , conv2d_top_inst._11180_.SCD , conv2d_top_inst._11179_.SCD , 
     conv2d_top_inst._11178_.SCD , conv2d_top_inst._11177_.SCD , conv2d_top_inst._11176_.SCD , 
     conv2d_top_inst._11175_.SCD , conv2d_top_inst._11174_.SCD , conv2d_top_inst._11173_.SCD , 
     conv2d_top_inst._11172_.SCD , conv2d_top_inst._11171_.SCD , conv2d_top_inst._11170_.SCD , 
     conv2d_top_inst._11169_.SCD , conv2d_top_inst._11168_.SCD , conv2d_top_inst._11167_.SCD , 
     conv2d_top_inst._11166_.SCD };
end

assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sobus[47] = conv2d_top_inst.ts_0_lockup_dffn_clkc1_intno47_i.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sobus[46] = conv2d_top_inst._11212_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sobus[45] = conv2d_top_inst._11211_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sobus[44] = conv2d_top_inst._11210_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sobus[43] = conv2d_top_inst._11209_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sobus[42] = conv2d_top_inst._11208_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sobus[41] = conv2d_top_inst._11207_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sobus[40] = conv2d_top_inst._11206_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sobus[39] = conv2d_top_inst._11205_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sobus[38] = conv2d_top_inst._11204_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sobus[37] = conv2d_top_inst._11203_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sobus[36] = conv2d_top_inst._11202_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sobus[35] = conv2d_top_inst._11201_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sobus[34] = conv2d_top_inst._11200_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sobus[33] = conv2d_top_inst._11199_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sobus[32] = conv2d_top_inst._11198_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sobus[31] = conv2d_top_inst._11197_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sobus[30] = conv2d_top_inst._11196_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sobus[29] = conv2d_top_inst._11195_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sobus[28] = conv2d_top_inst._11194_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sobus[27] = conv2d_top_inst._11193_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sobus[26] = conv2d_top_inst._11192_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sobus[25] = conv2d_top_inst._11191_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sobus[24] = conv2d_top_inst._11190_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sobus[23] = conv2d_top_inst._11189_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sobus[22] = conv2d_top_inst._11188_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sobus[21] = conv2d_top_inst._11187_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sobus[20] = conv2d_top_inst._11186_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sobus[19] = conv2d_top_inst._11185_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sobus[18] = conv2d_top_inst._11184_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sobus[17] = conv2d_top_inst._11183_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sobus[16] = conv2d_top_inst._11182_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sobus[15] = conv2d_top_inst._11181_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sobus[14] = conv2d_top_inst._11180_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sobus[13] = conv2d_top_inst._11179_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sobus[12] = conv2d_top_inst._11178_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sobus[11] = conv2d_top_inst._11177_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sobus[10] = conv2d_top_inst._11176_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sobus[9] = conv2d_top_inst._11175_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sobus[8] = conv2d_top_inst._11174_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sobus[7] = conv2d_top_inst._11173_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sobus[6] = conv2d_top_inst._11172_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sobus[5] = conv2d_top_inst._11171_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sobus[4] = conv2d_top_inst._11170_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sobus[3] = conv2d_top_inst._11169_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sobus[2] = conv2d_top_inst._11168_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sobus[1] = conv2d_top_inst._11167_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sobus[0] = conv2d_top_inst._11166_.Q;

reg[47:0]    _exp_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sobus, _msk_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sobus, _frc_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sibus;
wire[47:0]   _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sobus;

event  force_frc_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sibus;
always @(force_frc_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sibus) begin
force  {conv2d_top_inst._11261_.SCD , conv2d_top_inst._11260_.SCD , conv2d_top_inst._11259_.SCD , 
     conv2d_top_inst._11258_.SCD , conv2d_top_inst._11257_.SCD , conv2d_top_inst._11256_.SCD , 
     conv2d_top_inst._11255_.SCD , conv2d_top_inst._11254_.SCD , conv2d_top_inst._11253_.SCD , 
     conv2d_top_inst._11252_.SCD , conv2d_top_inst._11251_.SCD , conv2d_top_inst._11250_.SCD , 
     conv2d_top_inst._11249_.SCD , conv2d_top_inst._11248_.SCD , conv2d_top_inst._11247_.SCD , 
     conv2d_top_inst._11246_.SCD , conv2d_top_inst._11245_.SCD , conv2d_top_inst._11244_.SCD , 
     conv2d_top_inst._11243_.SCD , conv2d_top_inst._11242_.SCD , conv2d_top_inst._11241_.SCD , 
     conv2d_top_inst._11240_.SCD , conv2d_top_inst._11239_.SCD , conv2d_top_inst._11238_.SCD , 
     conv2d_top_inst._11237_.SCD , conv2d_top_inst._11236_.SCD , conv2d_top_inst._11235_.SCD , 
     conv2d_top_inst._11234_.SCD , conv2d_top_inst._11233_.SCD , conv2d_top_inst._11232_.SCD , 
     conv2d_top_inst._11231_.SCD , conv2d_top_inst._11230_.SCD , conv2d_top_inst._11229_.SCD , 
     conv2d_top_inst._11228_.SCD , conv2d_top_inst._11227_.SCD , conv2d_top_inst._11226_.SCD , 
     conv2d_top_inst._11225_.SCD , conv2d_top_inst._11224_.SCD , conv2d_top_inst._11223_.SCD , 
     conv2d_top_inst._11222_.SCD , conv2d_top_inst._11221_.SCD , conv2d_top_inst._11220_.SCD , 
     conv2d_top_inst._11219_.SCD , conv2d_top_inst._11218_.SCD , conv2d_top_inst._11217_.SCD , 
     conv2d_top_inst._11216_.SCD , conv2d_top_inst._11215_.SCD , conv2d_top_inst._11214_.SCD  } = _frc_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sibus[47:0];
end


event release_frc_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sibus;
always @(release_frc_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sibus) begin
release  {conv2d_top_inst._11261_.SCD , conv2d_top_inst._11260_.SCD , 
     conv2d_top_inst._11259_.SCD , conv2d_top_inst._11258_.SCD , conv2d_top_inst._11257_.SCD , 
     conv2d_top_inst._11256_.SCD , conv2d_top_inst._11255_.SCD , conv2d_top_inst._11254_.SCD , 
     conv2d_top_inst._11253_.SCD , conv2d_top_inst._11252_.SCD , conv2d_top_inst._11251_.SCD , 
     conv2d_top_inst._11250_.SCD , conv2d_top_inst._11249_.SCD , conv2d_top_inst._11248_.SCD , 
     conv2d_top_inst._11247_.SCD , conv2d_top_inst._11246_.SCD , conv2d_top_inst._11245_.SCD , 
     conv2d_top_inst._11244_.SCD , conv2d_top_inst._11243_.SCD , conv2d_top_inst._11242_.SCD , 
     conv2d_top_inst._11241_.SCD , conv2d_top_inst._11240_.SCD , conv2d_top_inst._11239_.SCD , 
     conv2d_top_inst._11238_.SCD , conv2d_top_inst._11237_.SCD , conv2d_top_inst._11236_.SCD , 
     conv2d_top_inst._11235_.SCD , conv2d_top_inst._11234_.SCD , conv2d_top_inst._11233_.SCD , 
     conv2d_top_inst._11232_.SCD , conv2d_top_inst._11231_.SCD , conv2d_top_inst._11230_.SCD , 
     conv2d_top_inst._11229_.SCD , conv2d_top_inst._11228_.SCD , conv2d_top_inst._11227_.SCD , 
     conv2d_top_inst._11226_.SCD , conv2d_top_inst._11225_.SCD , conv2d_top_inst._11224_.SCD , 
     conv2d_top_inst._11223_.SCD , conv2d_top_inst._11222_.SCD , conv2d_top_inst._11221_.SCD , 
     conv2d_top_inst._11220_.SCD , conv2d_top_inst._11219_.SCD , conv2d_top_inst._11218_.SCD , 
     conv2d_top_inst._11217_.SCD , conv2d_top_inst._11216_.SCD , conv2d_top_inst._11215_.SCD , 
     conv2d_top_inst._11214_.SCD };
end

assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sobus[47] = conv2d_top_inst.ts_0_lockup_dffn_clkc2_intno95_i.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sobus[46] = conv2d_top_inst._11260_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sobus[45] = conv2d_top_inst._11259_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sobus[44] = conv2d_top_inst._11258_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sobus[43] = conv2d_top_inst._11257_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sobus[42] = conv2d_top_inst._11256_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sobus[41] = conv2d_top_inst._11255_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sobus[40] = conv2d_top_inst._11254_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sobus[39] = conv2d_top_inst._11253_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sobus[38] = conv2d_top_inst._11252_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sobus[37] = conv2d_top_inst._11251_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sobus[36] = conv2d_top_inst._11250_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sobus[35] = conv2d_top_inst._11249_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sobus[34] = conv2d_top_inst._11248_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sobus[33] = conv2d_top_inst._11247_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sobus[32] = conv2d_top_inst._11246_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sobus[31] = conv2d_top_inst._11245_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sobus[30] = conv2d_top_inst._11244_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sobus[29] = conv2d_top_inst._11243_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sobus[28] = conv2d_top_inst._11242_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sobus[27] = conv2d_top_inst._11241_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sobus[26] = conv2d_top_inst._11240_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sobus[25] = conv2d_top_inst._11239_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sobus[24] = conv2d_top_inst._11238_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sobus[23] = conv2d_top_inst._11237_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sobus[22] = conv2d_top_inst._11236_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sobus[21] = conv2d_top_inst._11235_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sobus[20] = conv2d_top_inst._11234_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sobus[19] = conv2d_top_inst._11233_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sobus[18] = conv2d_top_inst._11232_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sobus[17] = conv2d_top_inst._11231_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sobus[16] = conv2d_top_inst._11230_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sobus[15] = conv2d_top_inst._11229_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sobus[14] = conv2d_top_inst._11228_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sobus[13] = conv2d_top_inst._11227_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sobus[12] = conv2d_top_inst._11226_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sobus[11] = conv2d_top_inst._11225_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sobus[10] = conv2d_top_inst._11224_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sobus[9] = conv2d_top_inst._11223_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sobus[8] = conv2d_top_inst._11222_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sobus[7] = conv2d_top_inst._11221_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sobus[6] = conv2d_top_inst._11220_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sobus[5] = conv2d_top_inst._11219_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sobus[4] = conv2d_top_inst._11218_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sobus[3] = conv2d_top_inst._11217_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sobus[2] = conv2d_top_inst._11216_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sobus[1] = conv2d_top_inst._11215_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sobus[0] = conv2d_top_inst._11214_.Q;

reg[46:0]    _exp_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sobus, _msk_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sobus, _frc_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sibus;
wire[46:0]   _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sobus;

event  force_frc_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sibus;
always @(force_frc_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sibus) begin
force  {conv2d_top_inst._11308_.SCD , conv2d_top_inst._11307_.SCD , conv2d_top_inst._11306_.SCD , 
     conv2d_top_inst._11305_.SCD , conv2d_top_inst._11304_.SCD , conv2d_top_inst._11303_.SCD , 
     conv2d_top_inst._11302_.SCD , conv2d_top_inst._11301_.SCD , conv2d_top_inst._11300_.SCD , 
     conv2d_top_inst._11299_.SCD , conv2d_top_inst._11298_.SCD , conv2d_top_inst._11297_.SCD , 
     conv2d_top_inst._11296_.SCD , conv2d_top_inst._11295_.SCD , conv2d_top_inst._11294_.SCD , 
     conv2d_top_inst._11293_.SCD , conv2d_top_inst._11292_.SCD , conv2d_top_inst._11291_.SCD , 
     conv2d_top_inst._11290_.SCD , conv2d_top_inst._11289_.SCD , conv2d_top_inst._11288_.SCD , 
     conv2d_top_inst._11287_.SCD , conv2d_top_inst._11286_.SCD , conv2d_top_inst._11285_.SCD , 
     conv2d_top_inst._11284_.SCD , conv2d_top_inst._11283_.SCD , conv2d_top_inst._11282_.SCD , 
     conv2d_top_inst._11281_.SCD , conv2d_top_inst._11280_.SCD , conv2d_top_inst._11279_.SCD , 
     conv2d_top_inst._11278_.SCD , conv2d_top_inst._11277_.SCD , conv2d_top_inst._11276_.SCD , 
     conv2d_top_inst._11275_.SCD , conv2d_top_inst._11274_.SCD , conv2d_top_inst._11273_.SCD , 
     conv2d_top_inst._11272_.SCD , conv2d_top_inst._11271_.SCD , conv2d_top_inst._11270_.SCD , 
     conv2d_top_inst._11269_.SCD , conv2d_top_inst._11268_.SCD , conv2d_top_inst._11267_.SCD , 
     conv2d_top_inst._11266_.SCD , conv2d_top_inst._11265_.SCD , conv2d_top_inst._11264_.SCD , 
     conv2d_top_inst._11263_.SCD , conv2d_top_inst._11262_.SCD  } = _frc_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sibus[46:0];
end


event release_frc_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sibus;
always @(release_frc_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sibus) begin
release  {conv2d_top_inst._11308_.SCD , conv2d_top_inst._11307_.SCD , 
     conv2d_top_inst._11306_.SCD , conv2d_top_inst._11305_.SCD , conv2d_top_inst._11304_.SCD , 
     conv2d_top_inst._11303_.SCD , conv2d_top_inst._11302_.SCD , conv2d_top_inst._11301_.SCD , 
     conv2d_top_inst._11300_.SCD , conv2d_top_inst._11299_.SCD , conv2d_top_inst._11298_.SCD , 
     conv2d_top_inst._11297_.SCD , conv2d_top_inst._11296_.SCD , conv2d_top_inst._11295_.SCD , 
     conv2d_top_inst._11294_.SCD , conv2d_top_inst._11293_.SCD , conv2d_top_inst._11292_.SCD , 
     conv2d_top_inst._11291_.SCD , conv2d_top_inst._11290_.SCD , conv2d_top_inst._11289_.SCD , 
     conv2d_top_inst._11288_.SCD , conv2d_top_inst._11287_.SCD , conv2d_top_inst._11286_.SCD , 
     conv2d_top_inst._11285_.SCD , conv2d_top_inst._11284_.SCD , conv2d_top_inst._11283_.SCD , 
     conv2d_top_inst._11282_.SCD , conv2d_top_inst._11281_.SCD , conv2d_top_inst._11280_.SCD , 
     conv2d_top_inst._11279_.SCD , conv2d_top_inst._11278_.SCD , conv2d_top_inst._11277_.SCD , 
     conv2d_top_inst._11276_.SCD , conv2d_top_inst._11275_.SCD , conv2d_top_inst._11274_.SCD , 
     conv2d_top_inst._11273_.SCD , conv2d_top_inst._11272_.SCD , conv2d_top_inst._11271_.SCD , 
     conv2d_top_inst._11270_.SCD , conv2d_top_inst._11269_.SCD , conv2d_top_inst._11268_.SCD , 
     conv2d_top_inst._11267_.SCD , conv2d_top_inst._11266_.SCD , conv2d_top_inst._11265_.SCD , 
     conv2d_top_inst._11264_.SCD , conv2d_top_inst._11263_.SCD , conv2d_top_inst._11262_.SCD 
     };
end

assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sobus[46] = conv2d_top_inst.ts_0_lockup_dffn_clkc3_intno142_i.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sobus[45] = conv2d_top_inst._11307_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sobus[44] = conv2d_top_inst._11306_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sobus[43] = conv2d_top_inst._11305_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sobus[42] = conv2d_top_inst._11304_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sobus[41] = conv2d_top_inst._11303_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sobus[40] = conv2d_top_inst._11302_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sobus[39] = conv2d_top_inst._11301_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sobus[38] = conv2d_top_inst._11300_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sobus[37] = conv2d_top_inst._11299_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sobus[36] = conv2d_top_inst._11298_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sobus[35] = conv2d_top_inst._11297_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sobus[34] = conv2d_top_inst._11296_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sobus[33] = conv2d_top_inst._11295_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sobus[32] = conv2d_top_inst._11294_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sobus[31] = conv2d_top_inst._11293_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sobus[30] = conv2d_top_inst._11292_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sobus[29] = conv2d_top_inst._11291_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sobus[28] = conv2d_top_inst._11290_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sobus[27] = conv2d_top_inst._11289_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sobus[26] = conv2d_top_inst._11288_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sobus[25] = conv2d_top_inst._11287_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sobus[24] = conv2d_top_inst._11286_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sobus[23] = conv2d_top_inst._11285_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sobus[22] = conv2d_top_inst._11284_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sobus[21] = conv2d_top_inst._11283_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sobus[20] = conv2d_top_inst._11282_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sobus[19] = conv2d_top_inst._11281_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sobus[18] = conv2d_top_inst._11280_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sobus[17] = conv2d_top_inst._11279_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sobus[16] = conv2d_top_inst._11278_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sobus[15] = conv2d_top_inst._11277_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sobus[14] = conv2d_top_inst._11276_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sobus[13] = conv2d_top_inst._11275_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sobus[12] = conv2d_top_inst._11274_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sobus[11] = conv2d_top_inst._11273_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sobus[10] = conv2d_top_inst._11272_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sobus[9] = conv2d_top_inst._11271_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sobus[8] = conv2d_top_inst._11270_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sobus[7] = conv2d_top_inst._11269_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sobus[6] = conv2d_top_inst._11268_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sobus[5] = conv2d_top_inst._11267_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sobus[4] = conv2d_top_inst._11266_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sobus[3] = conv2d_top_inst._11265_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sobus[2] = conv2d_top_inst._11264_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sobus[1] = conv2d_top_inst._11263_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sobus[0] = conv2d_top_inst._11262_.Q;

reg[46:0]    _exp_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sobus, _msk_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sobus, _frc_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sibus;
wire[46:0]   _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sobus;

event  force_frc_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sibus;
always @(force_frc_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sibus) begin
force  {conv2d_top_inst._11355_.SCD , conv2d_top_inst._11354_.SCD , conv2d_top_inst._11353_.SCD , 
     conv2d_top_inst._11352_.SCD , conv2d_top_inst._11351_.SCD , conv2d_top_inst._11350_.SCD , 
     conv2d_top_inst._11349_.SCD , conv2d_top_inst._11348_.SCD , conv2d_top_inst._11347_.SCD , 
     conv2d_top_inst._11346_.SCD , conv2d_top_inst._11345_.SCD , conv2d_top_inst._11344_.SCD , 
     conv2d_top_inst._11343_.SCD , conv2d_top_inst._11342_.SCD , conv2d_top_inst._11341_.SCD , 
     conv2d_top_inst._11340_.SCD , conv2d_top_inst._11339_.SCD , conv2d_top_inst._11338_.SCD , 
     conv2d_top_inst._11337_.SCD , conv2d_top_inst._11336_.SCD , conv2d_top_inst._11335_.SCD , 
     conv2d_top_inst._11334_.SCD , conv2d_top_inst._11333_.SCD , conv2d_top_inst._11332_.SCD , 
     conv2d_top_inst._11331_.SCD , conv2d_top_inst._11330_.SCD , conv2d_top_inst._11329_.SCD , 
     conv2d_top_inst._11328_.SCD , conv2d_top_inst._11327_.SCD , conv2d_top_inst._11326_.SCD , 
     conv2d_top_inst._11325_.SCD , conv2d_top_inst._11324_.SCD , conv2d_top_inst._11323_.SCD , 
     conv2d_top_inst._11322_.SCD , conv2d_top_inst._11321_.SCD , conv2d_top_inst._11320_.SCD , 
     conv2d_top_inst._11319_.SCD , conv2d_top_inst._11318_.SCD , conv2d_top_inst._11317_.SCD , 
     conv2d_top_inst._11316_.SCD , conv2d_top_inst._11315_.SCD , conv2d_top_inst._11314_.SCD , 
     conv2d_top_inst._11313_.SCD , conv2d_top_inst._11312_.SCD , conv2d_top_inst._11311_.SCD , 
     conv2d_top_inst._11310_.SCD , conv2d_top_inst._11309_.SCD  } = _frc_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sibus[46:0];
end


event release_frc_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sibus;
always @(release_frc_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sibus) begin
release  {conv2d_top_inst._11355_.SCD , conv2d_top_inst._11354_.SCD , 
     conv2d_top_inst._11353_.SCD , conv2d_top_inst._11352_.SCD , conv2d_top_inst._11351_.SCD , 
     conv2d_top_inst._11350_.SCD , conv2d_top_inst._11349_.SCD , conv2d_top_inst._11348_.SCD , 
     conv2d_top_inst._11347_.SCD , conv2d_top_inst._11346_.SCD , conv2d_top_inst._11345_.SCD , 
     conv2d_top_inst._11344_.SCD , conv2d_top_inst._11343_.SCD , conv2d_top_inst._11342_.SCD , 
     conv2d_top_inst._11341_.SCD , conv2d_top_inst._11340_.SCD , conv2d_top_inst._11339_.SCD , 
     conv2d_top_inst._11338_.SCD , conv2d_top_inst._11337_.SCD , conv2d_top_inst._11336_.SCD , 
     conv2d_top_inst._11335_.SCD , conv2d_top_inst._11334_.SCD , conv2d_top_inst._11333_.SCD , 
     conv2d_top_inst._11332_.SCD , conv2d_top_inst._11331_.SCD , conv2d_top_inst._11330_.SCD , 
     conv2d_top_inst._11329_.SCD , conv2d_top_inst._11328_.SCD , conv2d_top_inst._11327_.SCD , 
     conv2d_top_inst._11326_.SCD , conv2d_top_inst._11325_.SCD , conv2d_top_inst._11324_.SCD , 
     conv2d_top_inst._11323_.SCD , conv2d_top_inst._11322_.SCD , conv2d_top_inst._11321_.SCD , 
     conv2d_top_inst._11320_.SCD , conv2d_top_inst._11319_.SCD , conv2d_top_inst._11318_.SCD , 
     conv2d_top_inst._11317_.SCD , conv2d_top_inst._11316_.SCD , conv2d_top_inst._11315_.SCD , 
     conv2d_top_inst._11314_.SCD , conv2d_top_inst._11313_.SCD , conv2d_top_inst._11312_.SCD , 
     conv2d_top_inst._11311_.SCD , conv2d_top_inst._11310_.SCD , conv2d_top_inst._11309_.SCD 
     };
end

assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sobus[46] = conv2d_top_inst.ts_0_lockup_dffn_clkc4_intno189_i.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sobus[45] = conv2d_top_inst._11354_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sobus[44] = conv2d_top_inst._11353_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sobus[43] = conv2d_top_inst._11352_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sobus[42] = conv2d_top_inst._11351_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sobus[41] = conv2d_top_inst._11350_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sobus[40] = conv2d_top_inst._11349_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sobus[39] = conv2d_top_inst._11348_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sobus[38] = conv2d_top_inst._11347_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sobus[37] = conv2d_top_inst._11346_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sobus[36] = conv2d_top_inst._11345_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sobus[35] = conv2d_top_inst._11344_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sobus[34] = conv2d_top_inst._11343_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sobus[33] = conv2d_top_inst._11342_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sobus[32] = conv2d_top_inst._11341_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sobus[31] = conv2d_top_inst._11340_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sobus[30] = conv2d_top_inst._11339_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sobus[29] = conv2d_top_inst._11338_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sobus[28] = conv2d_top_inst._11337_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sobus[27] = conv2d_top_inst._11336_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sobus[26] = conv2d_top_inst._11335_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sobus[25] = conv2d_top_inst._11334_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sobus[24] = conv2d_top_inst._11333_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sobus[23] = conv2d_top_inst._11332_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sobus[22] = conv2d_top_inst._11331_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sobus[21] = conv2d_top_inst._11330_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sobus[20] = conv2d_top_inst._11329_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sobus[19] = conv2d_top_inst._11328_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sobus[18] = conv2d_top_inst._11327_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sobus[17] = conv2d_top_inst._11326_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sobus[16] = conv2d_top_inst._11325_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sobus[15] = conv2d_top_inst._11324_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sobus[14] = conv2d_top_inst._11323_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sobus[13] = conv2d_top_inst._11322_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sobus[12] = conv2d_top_inst._11321_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sobus[11] = conv2d_top_inst._11320_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sobus[10] = conv2d_top_inst._11319_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sobus[9] = conv2d_top_inst._11318_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sobus[8] = conv2d_top_inst._11317_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sobus[7] = conv2d_top_inst._11316_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sobus[6] = conv2d_top_inst._11315_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sobus[5] = conv2d_top_inst._11314_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sobus[4] = conv2d_top_inst._11313_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sobus[3] = conv2d_top_inst._11312_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sobus[2] = conv2d_top_inst._11311_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sobus[1] = conv2d_top_inst._11310_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sobus[0] = conv2d_top_inst._11309_.Q;

reg[46:0]    _exp_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sobus, _msk_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sobus, _frc_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sibus;
wire[46:0]   _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sobus;

event  force_frc_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sibus;
always @(force_frc_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sibus) begin
force  {conv2d_top_inst._11402_.SCD , conv2d_top_inst._11401_.SCD , conv2d_top_inst._11400_.SCD , 
     conv2d_top_inst._11399_.SCD , conv2d_top_inst._11398_.SCD , conv2d_top_inst._11397_.SCD , 
     conv2d_top_inst._11396_.SCD , conv2d_top_inst._11395_.SCD , conv2d_top_inst._11394_.SCD , 
     conv2d_top_inst._11393_.SCD , conv2d_top_inst._11392_.SCD , conv2d_top_inst._11391_.SCD , 
     conv2d_top_inst._11390_.SCD , conv2d_top_inst._11389_.SCD , conv2d_top_inst._11388_.SCD , 
     conv2d_top_inst._11387_.SCD , conv2d_top_inst._11386_.SCD , conv2d_top_inst._11385_.SCD , 
     conv2d_top_inst._11384_.SCD , conv2d_top_inst._11383_.SCD , conv2d_top_inst._11382_.SCD , 
     conv2d_top_inst._11381_.SCD , conv2d_top_inst._11380_.SCD , conv2d_top_inst._11379_.SCD , 
     conv2d_top_inst._11378_.SCD , conv2d_top_inst._11377_.SCD , conv2d_top_inst._11376_.SCD , 
     conv2d_top_inst._11375_.SCD , conv2d_top_inst._11374_.SCD , conv2d_top_inst._11373_.SCD , 
     conv2d_top_inst._11372_.SCD , conv2d_top_inst._11371_.SCD , conv2d_top_inst._11370_.SCD , 
     conv2d_top_inst._11369_.SCD , conv2d_top_inst._11368_.SCD , conv2d_top_inst._11367_.SCD , 
     conv2d_top_inst._11366_.SCD , conv2d_top_inst._11365_.SCD , conv2d_top_inst._11364_.SCD , 
     conv2d_top_inst._11363_.SCD , conv2d_top_inst._11362_.SCD , conv2d_top_inst._11361_.SCD , 
     conv2d_top_inst._11360_.SCD , conv2d_top_inst._11359_.SCD , conv2d_top_inst._11358_.SCD , 
     conv2d_top_inst._11357_.SCD , conv2d_top_inst._11356_.SCD  } = _frc_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sibus[46:0];
end


event release_frc_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sibus;
always @(release_frc_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sibus) begin
release  {conv2d_top_inst._11402_.SCD , conv2d_top_inst._11401_.SCD , 
     conv2d_top_inst._11400_.SCD , conv2d_top_inst._11399_.SCD , conv2d_top_inst._11398_.SCD , 
     conv2d_top_inst._11397_.SCD , conv2d_top_inst._11396_.SCD , conv2d_top_inst._11395_.SCD , 
     conv2d_top_inst._11394_.SCD , conv2d_top_inst._11393_.SCD , conv2d_top_inst._11392_.SCD , 
     conv2d_top_inst._11391_.SCD , conv2d_top_inst._11390_.SCD , conv2d_top_inst._11389_.SCD , 
     conv2d_top_inst._11388_.SCD , conv2d_top_inst._11387_.SCD , conv2d_top_inst._11386_.SCD , 
     conv2d_top_inst._11385_.SCD , conv2d_top_inst._11384_.SCD , conv2d_top_inst._11383_.SCD , 
     conv2d_top_inst._11382_.SCD , conv2d_top_inst._11381_.SCD , conv2d_top_inst._11380_.SCD , 
     conv2d_top_inst._11379_.SCD , conv2d_top_inst._11378_.SCD , conv2d_top_inst._11377_.SCD , 
     conv2d_top_inst._11376_.SCD , conv2d_top_inst._11375_.SCD , conv2d_top_inst._11374_.SCD , 
     conv2d_top_inst._11373_.SCD , conv2d_top_inst._11372_.SCD , conv2d_top_inst._11371_.SCD , 
     conv2d_top_inst._11370_.SCD , conv2d_top_inst._11369_.SCD , conv2d_top_inst._11368_.SCD , 
     conv2d_top_inst._11367_.SCD , conv2d_top_inst._11366_.SCD , conv2d_top_inst._11365_.SCD , 
     conv2d_top_inst._11364_.SCD , conv2d_top_inst._11363_.SCD , conv2d_top_inst._11362_.SCD , 
     conv2d_top_inst._11361_.SCD , conv2d_top_inst._11360_.SCD , conv2d_top_inst._11359_.SCD , 
     conv2d_top_inst._11358_.SCD , conv2d_top_inst._11357_.SCD , conv2d_top_inst._11356_.SCD 
     };
end

assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sobus[46] = conv2d_top_inst.ts_0_lockup_dffn_clkc5_intno236_i.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sobus[45] = conv2d_top_inst._11401_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sobus[44] = conv2d_top_inst._11400_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sobus[43] = conv2d_top_inst._11399_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sobus[42] = conv2d_top_inst._11398_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sobus[41] = conv2d_top_inst._11397_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sobus[40] = conv2d_top_inst._11396_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sobus[39] = conv2d_top_inst._11395_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sobus[38] = conv2d_top_inst._11394_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sobus[37] = conv2d_top_inst._11393_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sobus[36] = conv2d_top_inst._11392_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sobus[35] = conv2d_top_inst._11391_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sobus[34] = conv2d_top_inst._11390_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sobus[33] = conv2d_top_inst._11389_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sobus[32] = conv2d_top_inst._11388_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sobus[31] = conv2d_top_inst._11387_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sobus[30] = conv2d_top_inst._11386_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sobus[29] = conv2d_top_inst._11385_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sobus[28] = conv2d_top_inst._11384_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sobus[27] = conv2d_top_inst._11383_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sobus[26] = conv2d_top_inst._11382_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sobus[25] = conv2d_top_inst._11381_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sobus[24] = conv2d_top_inst._11380_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sobus[23] = conv2d_top_inst._11379_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sobus[22] = conv2d_top_inst._11378_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sobus[21] = conv2d_top_inst._11377_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sobus[20] = conv2d_top_inst._11376_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sobus[19] = conv2d_top_inst._11375_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sobus[18] = conv2d_top_inst._11374_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sobus[17] = conv2d_top_inst._11373_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sobus[16] = conv2d_top_inst._11372_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sobus[15] = conv2d_top_inst._11371_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sobus[14] = conv2d_top_inst._11370_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sobus[13] = conv2d_top_inst._11369_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sobus[12] = conv2d_top_inst._11368_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sobus[11] = conv2d_top_inst._11367_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sobus[10] = conv2d_top_inst._11366_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sobus[9] = conv2d_top_inst._11365_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sobus[8] = conv2d_top_inst._11364_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sobus[7] = conv2d_top_inst._11363_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sobus[6] = conv2d_top_inst._11362_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sobus[5] = conv2d_top_inst._11361_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sobus[4] = conv2d_top_inst._11360_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sobus[3] = conv2d_top_inst._11359_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sobus[2] = conv2d_top_inst._11358_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sobus[1] = conv2d_top_inst._11357_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sobus[0] = conv2d_top_inst._11356_.Q;

reg[46:0]    _exp_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sobus, _msk_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sobus, _frc_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sibus;
wire[46:0]   _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sobus;

event  force_frc_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sibus;
always @(force_frc_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sibus) begin
force  {conv2d_top_inst._11449_.SCD , conv2d_top_inst._11448_.SCD , conv2d_top_inst._11447_.SCD , 
     conv2d_top_inst._11446_.SCD , conv2d_top_inst._11445_.SCD , conv2d_top_inst._11444_.SCD , 
     conv2d_top_inst._11443_.SCD , conv2d_top_inst._11442_.SCD , conv2d_top_inst._11441_.SCD , 
     conv2d_top_inst._11440_.SCD , conv2d_top_inst._11439_.SCD , conv2d_top_inst._11438_.SCD , 
     conv2d_top_inst._11437_.SCD , conv2d_top_inst._11436_.SCD , conv2d_top_inst._11435_.SCD , 
     conv2d_top_inst._11434_.SCD , conv2d_top_inst._11433_.SCD , conv2d_top_inst._11432_.SCD , 
     conv2d_top_inst._11431_.SCD , conv2d_top_inst._11430_.SCD , conv2d_top_inst._11429_.SCD , 
     conv2d_top_inst._11428_.SCD , conv2d_top_inst._11427_.SCD , conv2d_top_inst._11426_.SCD , 
     conv2d_top_inst._11425_.SCD , conv2d_top_inst._11424_.SCD , conv2d_top_inst._11423_.SCD , 
     conv2d_top_inst._11422_.SCD , conv2d_top_inst._11421_.SCD , conv2d_top_inst._11420_.SCD , 
     conv2d_top_inst._11419_.SCD , conv2d_top_inst._11418_.SCD , conv2d_top_inst._11417_.SCD , 
     conv2d_top_inst._11416_.SCD , conv2d_top_inst._11415_.SCD , conv2d_top_inst._11414_.SCD , 
     conv2d_top_inst._11413_.SCD , conv2d_top_inst._11412_.SCD , conv2d_top_inst._11411_.SCD , 
     conv2d_top_inst._11410_.SCD , conv2d_top_inst._11409_.SCD , conv2d_top_inst._11408_.SCD , 
     conv2d_top_inst._11407_.SCD , conv2d_top_inst._11406_.SCD , conv2d_top_inst._11405_.SCD , 
     conv2d_top_inst._11404_.SCD , conv2d_top_inst._11403_.SCD  } = _frc_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sibus[46:0];
end


event release_frc_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sibus;
always @(release_frc_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sibus) begin
release  {conv2d_top_inst._11449_.SCD , conv2d_top_inst._11448_.SCD , 
     conv2d_top_inst._11447_.SCD , conv2d_top_inst._11446_.SCD , conv2d_top_inst._11445_.SCD , 
     conv2d_top_inst._11444_.SCD , conv2d_top_inst._11443_.SCD , conv2d_top_inst._11442_.SCD , 
     conv2d_top_inst._11441_.SCD , conv2d_top_inst._11440_.SCD , conv2d_top_inst._11439_.SCD , 
     conv2d_top_inst._11438_.SCD , conv2d_top_inst._11437_.SCD , conv2d_top_inst._11436_.SCD , 
     conv2d_top_inst._11435_.SCD , conv2d_top_inst._11434_.SCD , conv2d_top_inst._11433_.SCD , 
     conv2d_top_inst._11432_.SCD , conv2d_top_inst._11431_.SCD , conv2d_top_inst._11430_.SCD , 
     conv2d_top_inst._11429_.SCD , conv2d_top_inst._11428_.SCD , conv2d_top_inst._11427_.SCD , 
     conv2d_top_inst._11426_.SCD , conv2d_top_inst._11425_.SCD , conv2d_top_inst._11424_.SCD , 
     conv2d_top_inst._11423_.SCD , conv2d_top_inst._11422_.SCD , conv2d_top_inst._11421_.SCD , 
     conv2d_top_inst._11420_.SCD , conv2d_top_inst._11419_.SCD , conv2d_top_inst._11418_.SCD , 
     conv2d_top_inst._11417_.SCD , conv2d_top_inst._11416_.SCD , conv2d_top_inst._11415_.SCD , 
     conv2d_top_inst._11414_.SCD , conv2d_top_inst._11413_.SCD , conv2d_top_inst._11412_.SCD , 
     conv2d_top_inst._11411_.SCD , conv2d_top_inst._11410_.SCD , conv2d_top_inst._11409_.SCD , 
     conv2d_top_inst._11408_.SCD , conv2d_top_inst._11407_.SCD , conv2d_top_inst._11406_.SCD , 
     conv2d_top_inst._11405_.SCD , conv2d_top_inst._11404_.SCD , conv2d_top_inst._11403_.SCD 
     };
end

assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sobus[46] = conv2d_top_inst.ts_0_lockup_dffn_clkc6_intno283_i.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sobus[45] = conv2d_top_inst._11448_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sobus[44] = conv2d_top_inst._11447_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sobus[43] = conv2d_top_inst._11446_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sobus[42] = conv2d_top_inst._11445_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sobus[41] = conv2d_top_inst._11444_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sobus[40] = conv2d_top_inst._11443_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sobus[39] = conv2d_top_inst._11442_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sobus[38] = conv2d_top_inst._11441_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sobus[37] = conv2d_top_inst._11440_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sobus[36] = conv2d_top_inst._11439_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sobus[35] = conv2d_top_inst._11438_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sobus[34] = conv2d_top_inst._11437_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sobus[33] = conv2d_top_inst._11436_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sobus[32] = conv2d_top_inst._11435_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sobus[31] = conv2d_top_inst._11434_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sobus[30] = conv2d_top_inst._11433_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sobus[29] = conv2d_top_inst._11432_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sobus[28] = conv2d_top_inst._11431_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sobus[27] = conv2d_top_inst._11430_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sobus[26] = conv2d_top_inst._11429_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sobus[25] = conv2d_top_inst._11428_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sobus[24] = conv2d_top_inst._11427_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sobus[23] = conv2d_top_inst._11426_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sobus[22] = conv2d_top_inst._11425_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sobus[21] = conv2d_top_inst._11424_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sobus[20] = conv2d_top_inst._11423_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sobus[19] = conv2d_top_inst._11422_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sobus[18] = conv2d_top_inst._11421_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sobus[17] = conv2d_top_inst._11420_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sobus[16] = conv2d_top_inst._11419_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sobus[15] = conv2d_top_inst._11418_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sobus[14] = conv2d_top_inst._11417_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sobus[13] = conv2d_top_inst._11416_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sobus[12] = conv2d_top_inst._11415_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sobus[11] = conv2d_top_inst._11414_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sobus[10] = conv2d_top_inst._11413_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sobus[9] = conv2d_top_inst._11412_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sobus[8] = conv2d_top_inst._11411_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sobus[7] = conv2d_top_inst._11410_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sobus[6] = conv2d_top_inst._11409_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sobus[5] = conv2d_top_inst._11408_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sobus[4] = conv2d_top_inst._11407_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sobus[3] = conv2d_top_inst._11406_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sobus[2] = conv2d_top_inst._11405_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sobus[1] = conv2d_top_inst._11404_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sobus[0] = conv2d_top_inst._11403_.Q;

reg[46:0]    _exp_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sobus, _msk_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sobus, _frc_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sibus;
wire[46:0]   _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sobus;

event  force_frc_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sibus;
always @(force_frc_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sibus) begin
force  {conv2d_top_inst._11496_.SCD , conv2d_top_inst._11495_.SCD , conv2d_top_inst._11494_.SCD , 
     conv2d_top_inst._11493_.SCD , conv2d_top_inst._11492_.SCD , conv2d_top_inst._11491_.SCD , 
     conv2d_top_inst._11490_.SCD , conv2d_top_inst._11489_.SCD , conv2d_top_inst._11488_.SCD , 
     conv2d_top_inst._11487_.SCD , conv2d_top_inst._11486_.SCD , conv2d_top_inst._11485_.SCD , 
     conv2d_top_inst._11484_.SCD , conv2d_top_inst._11483_.SCD , conv2d_top_inst._11482_.SCD , 
     conv2d_top_inst._11481_.SCD , conv2d_top_inst._11480_.SCD , conv2d_top_inst._11479_.SCD , 
     conv2d_top_inst._11478_.SCD , conv2d_top_inst._11477_.SCD , conv2d_top_inst._11476_.SCD , 
     conv2d_top_inst._11475_.SCD , conv2d_top_inst._11474_.SCD , conv2d_top_inst._11473_.SCD , 
     conv2d_top_inst._11472_.SCD , conv2d_top_inst._11471_.SCD , conv2d_top_inst._11470_.SCD , 
     conv2d_top_inst._11469_.SCD , conv2d_top_inst._11468_.SCD , conv2d_top_inst._11467_.SCD , 
     conv2d_top_inst._11466_.SCD , conv2d_top_inst._11465_.SCD , conv2d_top_inst._11464_.SCD , 
     conv2d_top_inst._11463_.SCD , conv2d_top_inst._11462_.SCD , conv2d_top_inst._11461_.SCD , 
     conv2d_top_inst._11460_.SCD , conv2d_top_inst._11459_.SCD , conv2d_top_inst._11458_.SCD , 
     conv2d_top_inst._11457_.SCD , conv2d_top_inst._11456_.SCD , conv2d_top_inst._11455_.SCD , 
     conv2d_top_inst._11454_.SCD , conv2d_top_inst._11453_.SCD , conv2d_top_inst._11452_.SCD , 
     conv2d_top_inst._11451_.SCD , conv2d_top_inst._11450_.SCD  } = _frc_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sibus[46:0];
end


event release_frc_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sibus;
always @(release_frc_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sibus) begin
release  {conv2d_top_inst._11496_.SCD , conv2d_top_inst._11495_.SCD , 
     conv2d_top_inst._11494_.SCD , conv2d_top_inst._11493_.SCD , conv2d_top_inst._11492_.SCD , 
     conv2d_top_inst._11491_.SCD , conv2d_top_inst._11490_.SCD , conv2d_top_inst._11489_.SCD , 
     conv2d_top_inst._11488_.SCD , conv2d_top_inst._11487_.SCD , conv2d_top_inst._11486_.SCD , 
     conv2d_top_inst._11485_.SCD , conv2d_top_inst._11484_.SCD , conv2d_top_inst._11483_.SCD , 
     conv2d_top_inst._11482_.SCD , conv2d_top_inst._11481_.SCD , conv2d_top_inst._11480_.SCD , 
     conv2d_top_inst._11479_.SCD , conv2d_top_inst._11478_.SCD , conv2d_top_inst._11477_.SCD , 
     conv2d_top_inst._11476_.SCD , conv2d_top_inst._11475_.SCD , conv2d_top_inst._11474_.SCD , 
     conv2d_top_inst._11473_.SCD , conv2d_top_inst._11472_.SCD , conv2d_top_inst._11471_.SCD , 
     conv2d_top_inst._11470_.SCD , conv2d_top_inst._11469_.SCD , conv2d_top_inst._11468_.SCD , 
     conv2d_top_inst._11467_.SCD , conv2d_top_inst._11466_.SCD , conv2d_top_inst._11465_.SCD , 
     conv2d_top_inst._11464_.SCD , conv2d_top_inst._11463_.SCD , conv2d_top_inst._11462_.SCD , 
     conv2d_top_inst._11461_.SCD , conv2d_top_inst._11460_.SCD , conv2d_top_inst._11459_.SCD , 
     conv2d_top_inst._11458_.SCD , conv2d_top_inst._11457_.SCD , conv2d_top_inst._11456_.SCD , 
     conv2d_top_inst._11455_.SCD , conv2d_top_inst._11454_.SCD , conv2d_top_inst._11453_.SCD , 
     conv2d_top_inst._11452_.SCD , conv2d_top_inst._11451_.SCD , conv2d_top_inst._11450_.SCD 
     };
end

assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sobus[46] = conv2d_top_inst.ts_0_lockup_dffn_clkc7_intno330_i.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sobus[45] = conv2d_top_inst._11495_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sobus[44] = conv2d_top_inst._11494_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sobus[43] = conv2d_top_inst._11493_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sobus[42] = conv2d_top_inst._11492_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sobus[41] = conv2d_top_inst._11491_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sobus[40] = conv2d_top_inst._11490_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sobus[39] = conv2d_top_inst._11489_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sobus[38] = conv2d_top_inst._11488_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sobus[37] = conv2d_top_inst._11487_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sobus[36] = conv2d_top_inst._11486_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sobus[35] = conv2d_top_inst._11485_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sobus[34] = conv2d_top_inst._11484_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sobus[33] = conv2d_top_inst._11483_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sobus[32] = conv2d_top_inst._11482_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sobus[31] = conv2d_top_inst._11481_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sobus[30] = conv2d_top_inst._11480_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sobus[29] = conv2d_top_inst._11479_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sobus[28] = conv2d_top_inst._11478_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sobus[27] = conv2d_top_inst._11477_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sobus[26] = conv2d_top_inst._11476_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sobus[25] = conv2d_top_inst._11475_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sobus[24] = conv2d_top_inst._11474_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sobus[23] = conv2d_top_inst._11473_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sobus[22] = conv2d_top_inst._11472_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sobus[21] = conv2d_top_inst._11471_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sobus[20] = conv2d_top_inst._11470_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sobus[19] = conv2d_top_inst._11469_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sobus[18] = conv2d_top_inst._11468_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sobus[17] = conv2d_top_inst._11467_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sobus[16] = conv2d_top_inst._11466_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sobus[15] = conv2d_top_inst._11465_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sobus[14] = conv2d_top_inst._11464_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sobus[13] = conv2d_top_inst._11463_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sobus[12] = conv2d_top_inst._11462_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sobus[11] = conv2d_top_inst._11461_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sobus[10] = conv2d_top_inst._11460_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sobus[9] = conv2d_top_inst._11459_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sobus[8] = conv2d_top_inst._11458_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sobus[7] = conv2d_top_inst._11457_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sobus[6] = conv2d_top_inst._11456_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sobus[5] = conv2d_top_inst._11455_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sobus[4] = conv2d_top_inst._11454_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sobus[3] = conv2d_top_inst._11453_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sobus[2] = conv2d_top_inst._11452_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sobus[1] = conv2d_top_inst._11451_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sobus[0] = conv2d_top_inst._11450_.Q;

reg[46:0]    _exp_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sobus, _msk_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sobus, _frc_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sibus;
wire[46:0]   _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sobus;

event  force_frc_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sibus;
always @(force_frc_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sibus) begin
force  {conv2d_top_inst._11543_.SCD , conv2d_top_inst._11542_.SCD , conv2d_top_inst._11541_.SCD , 
     conv2d_top_inst._11540_.SCD , conv2d_top_inst._11539_.SCD , conv2d_top_inst._11538_.SCD , 
     conv2d_top_inst._11537_.SCD , conv2d_top_inst._11536_.SCD , conv2d_top_inst._11535_.SCD , 
     conv2d_top_inst._11534_.SCD , conv2d_top_inst._11533_.SCD , conv2d_top_inst._11532_.SCD , 
     conv2d_top_inst._11531_.SCD , conv2d_top_inst._11530_.SCD , conv2d_top_inst._11529_.SCD , 
     conv2d_top_inst._11528_.SCD , conv2d_top_inst._11527_.SCD , conv2d_top_inst._11526_.SCD , 
     conv2d_top_inst._11525_.SCD , conv2d_top_inst._11524_.SCD , conv2d_top_inst._11523_.SCD , 
     conv2d_top_inst._11522_.SCD , conv2d_top_inst._11521_.SCD , conv2d_top_inst._11520_.SCD , 
     conv2d_top_inst._11519_.SCD , conv2d_top_inst._11518_.SCD , conv2d_top_inst._11517_.SCD , 
     conv2d_top_inst._11516_.SCD , conv2d_top_inst._11515_.SCD , conv2d_top_inst._11514_.SCD , 
     conv2d_top_inst._11513_.SCD , conv2d_top_inst._11512_.SCD , conv2d_top_inst._11511_.SCD , 
     conv2d_top_inst._11510_.SCD , conv2d_top_inst._11509_.SCD , conv2d_top_inst._11508_.SCD , 
     conv2d_top_inst._11507_.SCD , conv2d_top_inst._11506_.SCD , conv2d_top_inst._11505_.SCD , 
     conv2d_top_inst._11504_.SCD , conv2d_top_inst._11503_.SCD , conv2d_top_inst._11502_.SCD , 
     conv2d_top_inst._11501_.SCD , conv2d_top_inst._11500_.SCD , conv2d_top_inst._11499_.SCD , 
     conv2d_top_inst._11498_.SCD , conv2d_top_inst._11497_.SCD  } = _frc_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sibus[46:0];
end


event release_frc_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sibus;
always @(release_frc_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sibus) begin
release  {conv2d_top_inst._11543_.SCD , conv2d_top_inst._11542_.SCD , 
     conv2d_top_inst._11541_.SCD , conv2d_top_inst._11540_.SCD , conv2d_top_inst._11539_.SCD , 
     conv2d_top_inst._11538_.SCD , conv2d_top_inst._11537_.SCD , conv2d_top_inst._11536_.SCD , 
     conv2d_top_inst._11535_.SCD , conv2d_top_inst._11534_.SCD , conv2d_top_inst._11533_.SCD , 
     conv2d_top_inst._11532_.SCD , conv2d_top_inst._11531_.SCD , conv2d_top_inst._11530_.SCD , 
     conv2d_top_inst._11529_.SCD , conv2d_top_inst._11528_.SCD , conv2d_top_inst._11527_.SCD , 
     conv2d_top_inst._11526_.SCD , conv2d_top_inst._11525_.SCD , conv2d_top_inst._11524_.SCD , 
     conv2d_top_inst._11523_.SCD , conv2d_top_inst._11522_.SCD , conv2d_top_inst._11521_.SCD , 
     conv2d_top_inst._11520_.SCD , conv2d_top_inst._11519_.SCD , conv2d_top_inst._11518_.SCD , 
     conv2d_top_inst._11517_.SCD , conv2d_top_inst._11516_.SCD , conv2d_top_inst._11515_.SCD , 
     conv2d_top_inst._11514_.SCD , conv2d_top_inst._11513_.SCD , conv2d_top_inst._11512_.SCD , 
     conv2d_top_inst._11511_.SCD , conv2d_top_inst._11510_.SCD , conv2d_top_inst._11509_.SCD , 
     conv2d_top_inst._11508_.SCD , conv2d_top_inst._11507_.SCD , conv2d_top_inst._11506_.SCD , 
     conv2d_top_inst._11505_.SCD , conv2d_top_inst._11504_.SCD , conv2d_top_inst._11503_.SCD , 
     conv2d_top_inst._11502_.SCD , conv2d_top_inst._11501_.SCD , conv2d_top_inst._11500_.SCD , 
     conv2d_top_inst._11499_.SCD , conv2d_top_inst._11498_.SCD , conv2d_top_inst._11497_.SCD 
     };
end

assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sobus[46] = conv2d_top_inst.ts_0_lockup_dffn_clkc8_intno377_i.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sobus[45] = conv2d_top_inst._11542_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sobus[44] = conv2d_top_inst._11541_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sobus[43] = conv2d_top_inst._11540_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sobus[42] = conv2d_top_inst._11539_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sobus[41] = conv2d_top_inst._11538_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sobus[40] = conv2d_top_inst._11537_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sobus[39] = conv2d_top_inst._11536_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sobus[38] = conv2d_top_inst._11535_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sobus[37] = conv2d_top_inst._11534_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sobus[36] = conv2d_top_inst._11533_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sobus[35] = conv2d_top_inst._11532_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sobus[34] = conv2d_top_inst._11531_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sobus[33] = conv2d_top_inst._11530_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sobus[32] = conv2d_top_inst._11529_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sobus[31] = conv2d_top_inst._11528_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sobus[30] = conv2d_top_inst._11527_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sobus[29] = conv2d_top_inst._11526_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sobus[28] = conv2d_top_inst._11525_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sobus[27] = conv2d_top_inst._11524_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sobus[26] = conv2d_top_inst._11523_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sobus[25] = conv2d_top_inst._11522_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sobus[24] = conv2d_top_inst._11521_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sobus[23] = conv2d_top_inst._11520_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sobus[22] = conv2d_top_inst._11519_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sobus[21] = conv2d_top_inst._11518_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sobus[20] = conv2d_top_inst._11517_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sobus[19] = conv2d_top_inst._11516_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sobus[18] = conv2d_top_inst._11515_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sobus[17] = conv2d_top_inst._11514_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sobus[16] = conv2d_top_inst._11513_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sobus[15] = conv2d_top_inst._11512_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sobus[14] = conv2d_top_inst._11511_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sobus[13] = conv2d_top_inst._11510_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sobus[12] = conv2d_top_inst._11509_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sobus[11] = conv2d_top_inst._11508_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sobus[10] = conv2d_top_inst._11507_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sobus[9] = conv2d_top_inst._11506_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sobus[8] = conv2d_top_inst._11505_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sobus[7] = conv2d_top_inst._11504_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sobus[6] = conv2d_top_inst._11503_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sobus[5] = conv2d_top_inst._11502_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sobus[4] = conv2d_top_inst._11501_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sobus[3] = conv2d_top_inst._11500_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sobus[2] = conv2d_top_inst._11499_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sobus[1] = conv2d_top_inst._11498_.Q;
assign _sim_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sobus[0] = conv2d_top_inst._11497_.Q;

// Declare Variables for start of names in each chain
integer _conv2d_top_gate_tessent_edt_c1_inst__chain_1_start;
integer _conv2d_top_gate_tessent_edt_c1_inst__chain_2_start;
integer _conv2d_top_gate_tessent_edt_c1_inst__chain_3_start;
integer _conv2d_top_gate_tessent_edt_c1_inst__chain_4_start;
integer _conv2d_top_gate_tessent_edt_c1_inst__chain_5_start;
integer _conv2d_top_gate_tessent_edt_c1_inst__chain_6_start;
integer _conv2d_top_gate_tessent_edt_c1_inst__chain_7_start;
integer _conv2d_top_gate_tessent_edt_c1_inst__chain_8_start;

reg /* sparse */[279:0] _name_sobus[377:0];
initial begin 
   if(_change_path) begin 
     $sformat(_new_filename,"%0s/conv2d_edt_stuck_parallel.v.chain.name",_new_path); 
     $display("Loading %0s\n", _new_filename ); 
     $readmemh(_new_filename,_name_sobus,377,0); 
   end 
   else begin
     $display("Loading conv2d_edt_stuck_parallel.v.chain.name");
     $readmemh("conv2d_edt_stuck_parallel.v.chain.name",_name_sobus,377,0);
   end 
end 
task automatic process_sim_bit_compare_mismatch;
   input reg [8*44:1] chain_name;
   input reg [8*44:1] chain_name_org;
   input reg [8*35:1] cell_name;
   input reg sim_value;
   input reg exp_value;
   input integer cell_index;
   begin
        $write($realtime, "ns: Mismatch at chain %s cell %d name %s, Simulated %b, Expected %b\n",chain_name,cell_index,cell_name,sim_value,exp_value);
        if (_write_DIAG_file == 1) begin
          if (_DIAG_file_header == 0) begin
            if ((_start_pat > -1) && (_end_pat > -1)) begin
              $sformat(_tmp_filename, "conv2d_edt_stuck_parallel.v_%0d_%0d.fail",
                       _start_pat, _end_pat);
            end
            else if (_start_pat > -1) begin
              $sformat(_tmp_filename, "conv2d_edt_stuck_parallel.v_%0d.fail",
                       _start_pat);
            end
            else if (_end_pat > -1) begin
              $sformat(_tmp_filename, "conv2d_edt_stuck_parallel.v__%0d.fail",
                       _end_pat);
            end
            else begin
              $sformat(_tmp_filename, "conv2d_edt_stuck_parallel.v.fail");
            end
            if(_change_out_path) begin 
              $sformat(_tmp_filename, "%0s/%0s", _new_out_path, _tmp_filename);
            end
            _diag_file = $fopen(_tmp_filename);
            if (_diag_file == 0) begin
              $display("ERROR: Couldn't open .fail file %0s, simulation aborted\n", _tmp_filename);
              ->before_finish;
              #0;
              $finish;
            end
            if(_change_out_path) begin 
              $fwrite(_diag_file, "// This File is simulation generated (%0s/conv2d_edt_stuck_parallel.v)\n", _new_out_path);
            end
            else begin
              $fwrite(_diag_file, "// This File is simulation generated (conv2d_edt_stuck_parallel.v)\n");
            end
            $fwrite(_diag_file, "//format pattern\n");
            $fwrite(_diag_file, "//failure_buffer_limit_reached none\n");
            $fwrite(_diag_file, "//data_reference cell\n");
            $fwrite(_diag_file, "//pattern_id      chain/PO_name   cell_number   expected_value   simulated_value\n\n");
            _DIAG_file_header = 1;
          end
          if ((_chain_test_)&&(_diag_chain_header!=1)) begin
            $fwrite(_diag_file, "chain_test\n");
            _diag_chain_header = 1;
          end
          if ((_chain_test_!=1)&&(_diag_scan_header!=1)) begin
            $fwrite(_diag_file, "scan_test\n");
            _diag_scan_header = 1;
          end
          $fwrite(_diag_file, "%d  %s %d ", _pattern_count, chain_name_org, cell_index );
          if ((_pattern_count == _last_fail_pattern) && (_pattern_count == 0)) begin 
              _fail_pattern_cnt = 1; 
          end
          if (_pattern_count > _last_fail_pattern) begin 
             _fail_pattern_cnt = _fail_pattern_cnt + 1;
             _last_fail_pattern = _pattern_count;
          end

          case ( exp_value )
            1'b1: begin
                    $fwrite(_diag_file, " H"); 
                  end
            1'b0: begin
                    $fwrite(_diag_file, " L"); 
                  end
            1'bZ: begin
                    $fwrite(_diag_file, " Z"); 
                  end
          endcase
          case ( sim_value )
            1'b1: begin
                    $fwrite(_diag_file, " H  // %s\n", cell_name);
                  end
            1'b0: begin
                    $fwrite(_diag_file, " L  // %s\n", cell_name);
                  end
            1'bZ: begin
                    $fwrite(_diag_file, " Z  // %s\n", cell_name);
                  end
            1'bX: begin
                    $fwrite(_diag_file, " X  // %s\n", cell_name);
                  end
          endcase
        end
        if (_write_MASK_file == 1) begin
          if (_MASK_file_header == 0) begin
            if ((_start_pat > -1) && (_end_pat > -1)) begin
              $sformat(_tmp_filename, "conv2d_edt_stuck_parallel.v_%0d_%0d.mask",
                       _start_pat, _end_pat);
            end
            else if (_start_pat > -1) begin
              $sformat(_tmp_filename, "conv2d_edt_stuck_parallel.v_%0d.mask",
                       _start_pat);
            end
            else if (_end_pat > -1) begin
              $sformat(_tmp_filename, "conv2d_edt_stuck_parallel.v__%0d.mask",
                       _end_pat);
            end
            else begin
              $sformat(_tmp_filename, "conv2d_edt_stuck_parallel.v.mask");
            end
            if(_change_out_path) begin 
              $sformat(_tmp_filename, "%0s/%0s", _new_out_path, _tmp_filename);
            end
            _mask_file = $fopen(_tmp_filename);
            if (_mask_file == 0) begin
              $display("ERROR: Couldn't open .mask file %0s, simulation aborted\n", _tmp_filename);
              ->before_finish;
              #0;
              $finish;
            end
            $fwrite(_mask_file, "%s\n%s\n", "type mask", "");
            _MASK_file_header = 1;
          end
          if (_chain_test_ == 0) begin
            $fwrite(_mask_file, "%d %s %d\n",
             _pattern_count,chain_name_org,_report_bit_cnt);
          end
          if (_chain_test_ == 1) begin
            $fwrite(_mask_file, "// %d %s %d\n",
             _pattern_count,chain_name,_report_bit_cnt);
          end
        end
   end
endtask


event compare_exp_sim_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sobus;
always @(compare_exp_sim_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sobus) begin
 if (_do_compare) begin
  if ((_exp_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sobus&_msk_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sobus) !== (_sim_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sobus&_msk_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sobus)) begin
    $write($realtime, "ns: Simulated response for chain conv2d_top_gate_tessent_edt_c1_inst__chain_1: %b pattern %d cycle %d\n",_sim_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sobus,_pattern_count,_cycle_count);
    $write($realtime, "ns: Expected  response for chain conv2d_top_gate_tessent_edt_c1_inst__chain_1: %b pattern %d cycle %d\n",_exp_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sobus,_pattern_count,_cycle_count);
    _report_bit_cnt = 47 + _par_shift_cnt;
    for(_bit_count = 0;
        ((_bit_count < 48)&&((_miscompare_limit==0)||(_compare_fail<=_miscompare_limit)));
        _bit_count =_bit_count +1) begin
      if((_exp_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sobus[_bit_count]&_msk_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sobus[_bit_count]) !== (_sim_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sobus[_bit_count]&_msk_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sobus[_bit_count])) begin
         process_sim_bit_compare_mismatch("conv2d_top_gate_tessent_edt_c1_inst__chain_1","conv2d_top_gate_tessent_edt_c1_inst__chain_1",_name_sobus[(_conv2d_top_gate_tessent_edt_c1_inst__chain_1_start+_bit_count)],_sim_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sobus[_bit_count],_exp_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sobus[_bit_count],_report_bit_cnt);
      end
       _report_bit_cnt = _report_bit_cnt - 1;
    end // End For
     _compare_fail = _compare_fail + 1;
   end
 end // if _do_compare
end


event compare_exp_sim_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sobus;
always @(compare_exp_sim_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sobus) begin
 if (_do_compare) begin
  if ((_exp_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sobus&_msk_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sobus) !== (_sim_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sobus&_msk_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sobus)) begin
    $write($realtime, "ns: Simulated response for chain conv2d_top_gate_tessent_edt_c1_inst__chain_2: %b pattern %d cycle %d\n",_sim_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sobus,_pattern_count,_cycle_count);
    $write($realtime, "ns: Expected  response for chain conv2d_top_gate_tessent_edt_c1_inst__chain_2: %b pattern %d cycle %d\n",_exp_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sobus,_pattern_count,_cycle_count);
    _report_bit_cnt = 47 + _par_shift_cnt;
    for(_bit_count = 0;
        ((_bit_count < 48)&&((_miscompare_limit==0)||(_compare_fail<=_miscompare_limit)));
        _bit_count =_bit_count +1) begin
      if((_exp_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sobus[_bit_count]&_msk_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sobus[_bit_count]) !== (_sim_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sobus[_bit_count]&_msk_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sobus[_bit_count])) begin
         process_sim_bit_compare_mismatch("conv2d_top_gate_tessent_edt_c1_inst__chain_2","conv2d_top_gate_tessent_edt_c1_inst__chain_2",_name_sobus[(_conv2d_top_gate_tessent_edt_c1_inst__chain_2_start+_bit_count)],_sim_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sobus[_bit_count],_exp_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sobus[_bit_count],_report_bit_cnt);
      end
       _report_bit_cnt = _report_bit_cnt - 1;
    end // End For
     _compare_fail = _compare_fail + 1;
   end
 end // if _do_compare
end


event compare_exp_sim_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sobus;
always @(compare_exp_sim_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sobus) begin
 if (_do_compare) begin
  if ((_exp_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sobus&_msk_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sobus) !== (_sim_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sobus&_msk_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sobus)) begin
    $write($realtime, "ns: Simulated response for chain conv2d_top_gate_tessent_edt_c1_inst__chain_3: %b pattern %d cycle %d\n",_sim_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sobus,_pattern_count,_cycle_count);
    $write($realtime, "ns: Expected  response for chain conv2d_top_gate_tessent_edt_c1_inst__chain_3: %b pattern %d cycle %d\n",_exp_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sobus,_pattern_count,_cycle_count);
    _report_bit_cnt = 46 + _par_shift_cnt;
    for(_bit_count = 0;
        ((_bit_count < 47)&&((_miscompare_limit==0)||(_compare_fail<=_miscompare_limit)));
        _bit_count =_bit_count +1) begin
      if((_exp_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sobus[_bit_count]&_msk_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sobus[_bit_count]) !== (_sim_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sobus[_bit_count]&_msk_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sobus[_bit_count])) begin
         process_sim_bit_compare_mismatch("conv2d_top_gate_tessent_edt_c1_inst__chain_3","conv2d_top_gate_tessent_edt_c1_inst__chain_3",_name_sobus[(_conv2d_top_gate_tessent_edt_c1_inst__chain_3_start+_bit_count)],_sim_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sobus[_bit_count],_exp_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sobus[_bit_count],_report_bit_cnt);
      end
       _report_bit_cnt = _report_bit_cnt - 1;
    end // End For
     _compare_fail = _compare_fail + 1;
   end
 end // if _do_compare
end


event compare_exp_sim_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sobus;
always @(compare_exp_sim_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sobus) begin
 if (_do_compare) begin
  if ((_exp_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sobus&_msk_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sobus) !== (_sim_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sobus&_msk_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sobus)) begin
    $write($realtime, "ns: Simulated response for chain conv2d_top_gate_tessent_edt_c1_inst__chain_4: %b pattern %d cycle %d\n",_sim_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sobus,_pattern_count,_cycle_count);
    $write($realtime, "ns: Expected  response for chain conv2d_top_gate_tessent_edt_c1_inst__chain_4: %b pattern %d cycle %d\n",_exp_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sobus,_pattern_count,_cycle_count);
    _report_bit_cnt = 46 + _par_shift_cnt;
    for(_bit_count = 0;
        ((_bit_count < 47)&&((_miscompare_limit==0)||(_compare_fail<=_miscompare_limit)));
        _bit_count =_bit_count +1) begin
      if((_exp_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sobus[_bit_count]&_msk_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sobus[_bit_count]) !== (_sim_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sobus[_bit_count]&_msk_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sobus[_bit_count])) begin
         process_sim_bit_compare_mismatch("conv2d_top_gate_tessent_edt_c1_inst__chain_4","conv2d_top_gate_tessent_edt_c1_inst__chain_4",_name_sobus[(_conv2d_top_gate_tessent_edt_c1_inst__chain_4_start+_bit_count)],_sim_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sobus[_bit_count],_exp_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sobus[_bit_count],_report_bit_cnt);
      end
       _report_bit_cnt = _report_bit_cnt - 1;
    end // End For
     _compare_fail = _compare_fail + 1;
   end
 end // if _do_compare
end


event compare_exp_sim_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sobus;
always @(compare_exp_sim_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sobus) begin
 if (_do_compare) begin
  if ((_exp_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sobus&_msk_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sobus) !== (_sim_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sobus&_msk_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sobus)) begin
    $write($realtime, "ns: Simulated response for chain conv2d_top_gate_tessent_edt_c1_inst__chain_5: %b pattern %d cycle %d\n",_sim_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sobus,_pattern_count,_cycle_count);
    $write($realtime, "ns: Expected  response for chain conv2d_top_gate_tessent_edt_c1_inst__chain_5: %b pattern %d cycle %d\n",_exp_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sobus,_pattern_count,_cycle_count);
    _report_bit_cnt = 46 + _par_shift_cnt;
    for(_bit_count = 0;
        ((_bit_count < 47)&&((_miscompare_limit==0)||(_compare_fail<=_miscompare_limit)));
        _bit_count =_bit_count +1) begin
      if((_exp_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sobus[_bit_count]&_msk_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sobus[_bit_count]) !== (_sim_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sobus[_bit_count]&_msk_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sobus[_bit_count])) begin
         process_sim_bit_compare_mismatch("conv2d_top_gate_tessent_edt_c1_inst__chain_5","conv2d_top_gate_tessent_edt_c1_inst__chain_5",_name_sobus[(_conv2d_top_gate_tessent_edt_c1_inst__chain_5_start+_bit_count)],_sim_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sobus[_bit_count],_exp_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sobus[_bit_count],_report_bit_cnt);
      end
       _report_bit_cnt = _report_bit_cnt - 1;
    end // End For
     _compare_fail = _compare_fail + 1;
   end
 end // if _do_compare
end


event compare_exp_sim_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sobus;
always @(compare_exp_sim_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sobus) begin
 if (_do_compare) begin
  if ((_exp_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sobus&_msk_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sobus) !== (_sim_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sobus&_msk_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sobus)) begin
    $write($realtime, "ns: Simulated response for chain conv2d_top_gate_tessent_edt_c1_inst__chain_6: %b pattern %d cycle %d\n",_sim_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sobus,_pattern_count,_cycle_count);
    $write($realtime, "ns: Expected  response for chain conv2d_top_gate_tessent_edt_c1_inst__chain_6: %b pattern %d cycle %d\n",_exp_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sobus,_pattern_count,_cycle_count);
    _report_bit_cnt = 46 + _par_shift_cnt;
    for(_bit_count = 0;
        ((_bit_count < 47)&&((_miscompare_limit==0)||(_compare_fail<=_miscompare_limit)));
        _bit_count =_bit_count +1) begin
      if((_exp_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sobus[_bit_count]&_msk_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sobus[_bit_count]) !== (_sim_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sobus[_bit_count]&_msk_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sobus[_bit_count])) begin
         process_sim_bit_compare_mismatch("conv2d_top_gate_tessent_edt_c1_inst__chain_6","conv2d_top_gate_tessent_edt_c1_inst__chain_6",_name_sobus[(_conv2d_top_gate_tessent_edt_c1_inst__chain_6_start+_bit_count)],_sim_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sobus[_bit_count],_exp_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sobus[_bit_count],_report_bit_cnt);
      end
       _report_bit_cnt = _report_bit_cnt - 1;
    end // End For
     _compare_fail = _compare_fail + 1;
   end
 end // if _do_compare
end


event compare_exp_sim_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sobus;
always @(compare_exp_sim_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sobus) begin
 if (_do_compare) begin
  if ((_exp_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sobus&_msk_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sobus) !== (_sim_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sobus&_msk_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sobus)) begin
    $write($realtime, "ns: Simulated response for chain conv2d_top_gate_tessent_edt_c1_inst__chain_7: %b pattern %d cycle %d\n",_sim_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sobus,_pattern_count,_cycle_count);
    $write($realtime, "ns: Expected  response for chain conv2d_top_gate_tessent_edt_c1_inst__chain_7: %b pattern %d cycle %d\n",_exp_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sobus,_pattern_count,_cycle_count);
    _report_bit_cnt = 46 + _par_shift_cnt;
    for(_bit_count = 0;
        ((_bit_count < 47)&&((_miscompare_limit==0)||(_compare_fail<=_miscompare_limit)));
        _bit_count =_bit_count +1) begin
      if((_exp_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sobus[_bit_count]&_msk_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sobus[_bit_count]) !== (_sim_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sobus[_bit_count]&_msk_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sobus[_bit_count])) begin
         process_sim_bit_compare_mismatch("conv2d_top_gate_tessent_edt_c1_inst__chain_7","conv2d_top_gate_tessent_edt_c1_inst__chain_7",_name_sobus[(_conv2d_top_gate_tessent_edt_c1_inst__chain_7_start+_bit_count)],_sim_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sobus[_bit_count],_exp_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sobus[_bit_count],_report_bit_cnt);
      end
       _report_bit_cnt = _report_bit_cnt - 1;
    end // End For
     _compare_fail = _compare_fail + 1;
   end
 end // if _do_compare
end


event compare_exp_sim_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sobus;
always @(compare_exp_sim_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sobus) begin
 if (_do_compare) begin
  if ((_exp_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sobus&_msk_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sobus) !== (_sim_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sobus&_msk_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sobus)) begin
    $write($realtime, "ns: Simulated response for chain conv2d_top_gate_tessent_edt_c1_inst__chain_8: %b pattern %d cycle %d\n",_sim_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sobus,_pattern_count,_cycle_count);
    $write($realtime, "ns: Expected  response for chain conv2d_top_gate_tessent_edt_c1_inst__chain_8: %b pattern %d cycle %d\n",_exp_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sobus,_pattern_count,_cycle_count);
    _report_bit_cnt = 46 + _par_shift_cnt;
    for(_bit_count = 0;
        ((_bit_count < 47)&&((_miscompare_limit==0)||(_compare_fail<=_miscompare_limit)));
        _bit_count =_bit_count +1) begin
      if((_exp_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sobus[_bit_count]&_msk_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sobus[_bit_count]) !== (_sim_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sobus[_bit_count]&_msk_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sobus[_bit_count])) begin
         process_sim_bit_compare_mismatch("conv2d_top_gate_tessent_edt_c1_inst__chain_8","conv2d_top_gate_tessent_edt_c1_inst__chain_8",_name_sobus[(_conv2d_top_gate_tessent_edt_c1_inst__chain_8_start+_bit_count)],_sim_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sobus[_bit_count],_exp_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sobus[_bit_count],_report_bit_cnt);
      end
       _report_bit_cnt = _report_bit_cnt - 1;
    end // End For
     _compare_fail = _compare_fail + 1;
   end
 end // if _do_compare
end

reg[215:0]     mem [0:1242755];
conv2d_top conv2d_top_inst (.clk(clk), .rst(rst), 
     .\s_axil_awaddr[0] (\s_axil_awaddr[0] ), 
     .\s_axil_awaddr[1] (\s_axil_awaddr[1] ), 
     .\s_axil_awaddr[2] (\s_axil_awaddr[2] ), 
     .\s_axil_awaddr[3] (\s_axil_awaddr[3] ), 
     .\s_axil_awaddr[4] (\s_axil_awaddr[4] ), 
     .\s_axil_awaddr[5] (\s_axil_awaddr[5] ), 
     .\s_axil_awaddr[6] (\s_axil_awaddr[6] ), 
     .\s_axil_awaddr[7] (\s_axil_awaddr[7] ), 
     .\s_axil_awaddr[8] (\s_axil_awaddr[8] ), 
     .\s_axil_awaddr[9] (\s_axil_awaddr[9] ), 
     .\s_axil_awaddr[10] (\s_axil_awaddr[10] ), 
     .\s_axil_awaddr[11] (\s_axil_awaddr[11] ), 
     .\s_axil_awaddr[12] (\s_axil_awaddr[12] ), 
     .\s_axil_awaddr[13] (\s_axil_awaddr[13] ), 
     .\s_axil_awaddr[14] (\s_axil_awaddr[14] ), 
     .\s_axil_awaddr[15] (\s_axil_awaddr[15] ), 
     .\s_axil_awaddr[16] (\s_axil_awaddr[16] ), 
     .\s_axil_awaddr[17] (\s_axil_awaddr[17] ), 
     .\s_axil_awaddr[18] (\s_axil_awaddr[18] ), 
     .\s_axil_awaddr[19] (\s_axil_awaddr[19] ), 
     .\s_axil_awaddr[20] (\s_axil_awaddr[20] ), 
     .\s_axil_awaddr[21] (\s_axil_awaddr[21] ), 
     .\s_axil_awaddr[22] (\s_axil_awaddr[22] ), 
     .\s_axil_awaddr[23] (\s_axil_awaddr[23] ), 
     .\s_axil_awaddr[24] (\s_axil_awaddr[24] ), 
     .\s_axil_awaddr[25] (\s_axil_awaddr[25] ), 
     .\s_axil_awaddr[26] (\s_axil_awaddr[26] ), 
     .\s_axil_awaddr[27] (\s_axil_awaddr[27] ), 
     .\s_axil_awaddr[28] (\s_axil_awaddr[28] ), 
     .\s_axil_awaddr[29] (\s_axil_awaddr[29] ), 
     .\s_axil_awaddr[30] (\s_axil_awaddr[30] ), 
     .\s_axil_awaddr[31] (\s_axil_awaddr[31] ), 
     .s_axil_awvalid(s_axil_awvalid), 
     .\s_axil_wdata[0] (\s_axil_wdata[0] ), 
     .\s_axil_wdata[1] (\s_axil_wdata[1] ), 
     .\s_axil_wdata[2] (\s_axil_wdata[2] ), 
     .\s_axil_wdata[3] (\s_axil_wdata[3] ), 
     .\s_axil_wdata[4] (\s_axil_wdata[4] ), 
     .\s_axil_wdata[5] (\s_axil_wdata[5] ), 
     .\s_axil_wdata[6] (\s_axil_wdata[6] ), 
     .\s_axil_wdata[7] (\s_axil_wdata[7] ), 
     .\s_axil_wdata[8] (\s_axil_wdata[8] ), 
     .\s_axil_wdata[9] (\s_axil_wdata[9] ), 
     .\s_axil_wdata[10] (\s_axil_wdata[10] ), 
     .\s_axil_wdata[11] (\s_axil_wdata[11] ), 
     .\s_axil_wdata[12] (\s_axil_wdata[12] ), 
     .\s_axil_wdata[13] (\s_axil_wdata[13] ), 
     .\s_axil_wdata[14] (\s_axil_wdata[14] ), 
     .\s_axil_wdata[15] (\s_axil_wdata[15] ), 
     .\s_axil_wdata[16] (\s_axil_wdata[16] ), 
     .\s_axil_wdata[17] (\s_axil_wdata[17] ), 
     .\s_axil_wdata[18] (\s_axil_wdata[18] ), 
     .\s_axil_wdata[19] (\s_axil_wdata[19] ), 
     .\s_axil_wdata[20] (\s_axil_wdata[20] ), 
     .\s_axil_wdata[21] (\s_axil_wdata[21] ), 
     .\s_axil_wdata[22] (\s_axil_wdata[22] ), 
     .\s_axil_wdata[23] (\s_axil_wdata[23] ), 
     .\s_axil_wdata[24] (\s_axil_wdata[24] ), 
     .\s_axil_wdata[25] (\s_axil_wdata[25] ), 
     .\s_axil_wdata[26] (\s_axil_wdata[26] ), 
     .\s_axil_wdata[27] (\s_axil_wdata[27] ), 
     .\s_axil_wdata[28] (\s_axil_wdata[28] ), 
     .\s_axil_wdata[29] (\s_axil_wdata[29] ), 
     .\s_axil_wdata[30] (\s_axil_wdata[30] ), 
     .\s_axil_wdata[31] (\s_axil_wdata[31] ), 
     .\s_axil_wstrb[0] (\s_axil_wstrb[0] ), 
     .\s_axil_wstrb[1] (\s_axil_wstrb[1] ), 
     .\s_axil_wstrb[2] (\s_axil_wstrb[2] ), 
     .\s_axil_wstrb[3] (\s_axil_wstrb[3] ), 
     .s_axil_wvalid(s_axil_wvalid), 
     .s_axil_bready(s_axil_bready), 
     .\s_axil_araddr[0] (\s_axil_araddr[0] ), 
     .\s_axil_araddr[1] (\s_axil_araddr[1] ), 
     .\s_axil_araddr[2] (\s_axil_araddr[2] ), 
     .\s_axil_araddr[3] (\s_axil_araddr[3] ), 
     .\s_axil_araddr[4] (\s_axil_araddr[4] ), 
     .\s_axil_araddr[5] (\s_axil_araddr[5] ), 
     .\s_axil_araddr[6] (\s_axil_araddr[6] ), 
     .\s_axil_araddr[7] (\s_axil_araddr[7] ), 
     .\s_axil_araddr[8] (\s_axil_araddr[8] ), 
     .\s_axil_araddr[9] (\s_axil_araddr[9] ), 
     .\s_axil_araddr[10] (\s_axil_araddr[10] ), 
     .\s_axil_araddr[11] (\s_axil_araddr[11] ), 
     .\s_axil_araddr[12] (\s_axil_araddr[12] ), 
     .\s_axil_araddr[13] (\s_axil_araddr[13] ), 
     .\s_axil_araddr[14] (\s_axil_araddr[14] ), 
     .\s_axil_araddr[15] (\s_axil_araddr[15] ), 
     .\s_axil_araddr[16] (\s_axil_araddr[16] ), 
     .\s_axil_araddr[17] (\s_axil_araddr[17] ), 
     .\s_axil_araddr[18] (\s_axil_araddr[18] ), 
     .\s_axil_araddr[19] (\s_axil_araddr[19] ), 
     .\s_axil_araddr[20] (\s_axil_araddr[20] ), 
     .\s_axil_araddr[21] (\s_axil_araddr[21] ), 
     .\s_axil_araddr[22] (\s_axil_araddr[22] ), 
     .\s_axil_araddr[23] (\s_axil_araddr[23] ), 
     .\s_axil_araddr[24] (\s_axil_araddr[24] ), 
     .\s_axil_araddr[25] (\s_axil_araddr[25] ), 
     .\s_axil_araddr[26] (\s_axil_araddr[26] ), 
     .\s_axil_araddr[27] (\s_axil_araddr[27] ), 
     .\s_axil_araddr[28] (\s_axil_araddr[28] ), 
     .\s_axil_araddr[29] (\s_axil_araddr[29] ), 
     .\s_axil_araddr[30] (\s_axil_araddr[30] ), 
     .\s_axil_araddr[31] (\s_axil_araddr[31] ), 
     .s_axil_arvalid(s_axil_arvalid), 
     .s_axil_rready(s_axil_rready), .ijtag_tck(ijtag_tck), 
     .ijtag_reset(ijtag_reset), .ijtag_ce(ijtag_ce), 
     .ijtag_se(ijtag_se), .ijtag_ue(ijtag_ue), 
     .ijtag_sel(ijtag_sel), .ijtag_si(ijtag_si), 
     .edt_update(edt_update), 
     .\conv2d_top_gate_controller_c1_edt_channels_in[0] (\conv2d_top_gate_controller_c1_edt_channels_in[0] ), 
     .edt_clock(edt_clock), .scan_en(scan_en), 
     .s_axil_awready(s_axil_awready), 
     .s_axil_wready(s_axil_wready), 
     .\s_axil_bresp[0] (\s_axil_bresp[0] ), 
     .\s_axil_bresp[1] (\s_axil_bresp[1] ), 
     .s_axil_bvalid(s_axil_bvalid), 
     .s_axil_arready(s_axil_arready), 
     .\s_axil_rdata[0] (\s_axil_rdata[0] ), 
     .\s_axil_rdata[1] (\s_axil_rdata[1] ), 
     .\s_axil_rdata[2] (\s_axil_rdata[2] ), 
     .\s_axil_rdata[3] (\s_axil_rdata[3] ), 
     .\s_axil_rdata[4] (\s_axil_rdata[4] ), 
     .\s_axil_rdata[5] (\s_axil_rdata[5] ), 
     .\s_axil_rdata[6] (\s_axil_rdata[6] ), 
     .\s_axil_rdata[7] (\s_axil_rdata[7] ), 
     .\s_axil_rdata[8] (\s_axil_rdata[8] ), 
     .\s_axil_rdata[9] (\s_axil_rdata[9] ), 
     .\s_axil_rdata[10] (\s_axil_rdata[10] ), 
     .\s_axil_rdata[11] (\s_axil_rdata[11] ), 
     .\s_axil_rdata[12] (\s_axil_rdata[12] ), 
     .\s_axil_rdata[13] (\s_axil_rdata[13] ), 
     .\s_axil_rdata[14] (\s_axil_rdata[14] ), 
     .\s_axil_rdata[15] (\s_axil_rdata[15] ), 
     .\s_axil_rdata[16] (\s_axil_rdata[16] ), 
     .\s_axil_rdata[17] (\s_axil_rdata[17] ), 
     .\s_axil_rdata[18] (\s_axil_rdata[18] ), 
     .\s_axil_rdata[19] (\s_axil_rdata[19] ), 
     .\s_axil_rdata[20] (\s_axil_rdata[20] ), 
     .\s_axil_rdata[21] (\s_axil_rdata[21] ), 
     .\s_axil_rdata[22] (\s_axil_rdata[22] ), 
     .\s_axil_rdata[23] (\s_axil_rdata[23] ), 
     .\s_axil_rdata[24] (\s_axil_rdata[24] ), 
     .\s_axil_rdata[25] (\s_axil_rdata[25] ), 
     .\s_axil_rdata[26] (\s_axil_rdata[26] ), 
     .\s_axil_rdata[27] (\s_axil_rdata[27] ), 
     .\s_axil_rdata[28] (\s_axil_rdata[28] ), 
     .\s_axil_rdata[29] (\s_axil_rdata[29] ), 
     .\s_axil_rdata[30] (\s_axil_rdata[30] ), 
     .\s_axil_rdata[31] (\s_axil_rdata[31] ), 
     .\s_axil_rresp[0] (\s_axil_rresp[0] ), 
     .\s_axil_rresp[1] (\s_axil_rresp[1] ), 
     .s_axil_rvalid(s_axil_rvalid), .done(done), .busy(busy), 
     .ijtag_so(ijtag_so), 
     .\conv2d_top_gate_controller_c1_edt_channels_out[0] (\conv2d_top_gate_controller_c1_edt_channels_out[0] ));

initial begin
_in_restart = 0;
while (_in_restart < 2) begin
_in_restart = _in_restart + 1;
_restart_state     = -1;
if ($value$plusargs("RESTART=%d", _restart_state)) begin
  $display(" Found RESTART   %d", _restart_state);
end

if ((_in_restart < 2) || (_restart_state == 1)) begin
mgcdft_save_signal = 1'b0;
mgcdft_restart_signal = 1'b0;
if (_restart_state == 1) begin
  #0;
  mgcdft_restart_signal = 1'b1;
//  $display("Reading checkpoint conv2d_edt_stuck_parallel.v.dat");
//  $restart("conv2d_edt_stuck_parallel.v.dat");
end

#0;
mgcdft_save_signal = 1'b0;
mgcdft_restart_signal = 1'b0;
_compare_fail = 0;
_pattern_count = 0;
_cycle_count = 0;
_save_cycle_count = 0;
_write_DIAG_file = 0; // change to 1, to generate file
_write_MASK_file = 0; // change to 1, to generate file
_DIAG_file_header = 0;
_diag_file = 0;
_diag_chain_header = 0;
_diag_scan_header = 0;
_fail_pattern_cnt = 0;
_last_fail_pattern = 0;
_MASK_file_header = 0;
_mask_file = 0;
_chain_test_ = 0;
_par_shift_cnt = 0;
_report_bit_cnt = 0;
// Limit # of miscompares before aborting simulation (non-zero)
_miscompare_limit = 0; 
_end_vec_file_ok = 0; 
_msk_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sobus=48'b0;
_msk_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sobus=48'b0;
_msk_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sobus=47'b0;
_msk_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sobus=47'b0;
_msk_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sobus=47'b0;
_msk_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sobus=47'b0;
_msk_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sobus=47'b0;
_msk_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sobus=47'b0;
_run_testsetup = 1;
_in_testsetup = 1;
_start_pat      = -1;
_end_pat        = -1;
_end_after_setup = -1;
_no_setup       = -1;
_save_state     = -1;
_override_cfg   = 0;
_pat_num        = -1;
_in_range       = 1;
_do_compare     = 1;
_in_chaintest   = 0;

_skipped_patterns = 0;

_end_simulation   = 0;

if ($value$plusargs("STARTPAT=%d", _start_pat)) begin
  if (_start_pat > -1) begin
    $display(" Found Start pattern number %d", _start_pat);
    _in_range = 0;
    _do_compare = 0;
  end
  else begin
    $display(" Ignoring negative Start pattern number   %d", _start_pat);
    _start_pat = -1;
  end
end
if ($value$plusargs("ENDPAT=%d", _end_pat)) begin
  if (_end_pat > -1) begin
    $display(" Found End pattern number   %d", _end_pat);
  end
  else begin
    $display(" Ignoring negative End pattern number   %d", _end_pat);
    _end_pat = -1;
  end
end

if ($value$plusargs("CHAINTEST=%d", _in_chaintest)) begin
  if (_in_chaintest) begin
    $display(" Found ChainTest identifier %d", _in_chaintest);
  end
end

if ($value$plusargs("END_AFTER_SETUP=%d", _end_after_setup)) begin
  $display(" Found End after setup   %d", _end_after_setup);
  if (_end_after_setup > 0) begin
    _end_pat = 0;
    _in_chaintest = 1;
  end
end

if ($value$plusargs("SKIP_SETUP=%d", _no_setup)) begin
  $display(" Found Skip setup   %d", _no_setup);
  if (_no_setup > 0) begin
    if (_start_pat == -1) begin
      _start_pat = 0;
      _in_chaintest = 1;
    end
    _run_testsetup = 0;
    _in_range = 0;
    _do_compare = 0;
  end
end

if ($value$plusargs("SAVE=%d", _save_state)) begin
  $display(" Found SAVE   %d", _save_state);
end

if ($value$plusargs("CONFIG=%0s", _cfg_file_name)) begin
  $display(" Found CONFIG identifier   %0s", _cfg_file_name);
  _override_cfg = 1;
end
else begin
  _cfg_file_name = "conv2d_edt_stuck_parallel.v.cfg";
end

if ((_end_pat != -1) && (_end_pat < _start_pat)) begin
  _start_pat = -1;
  _in_range = 1;
  _do_compare = 1;
  $display("STARTPAT less than ENDPAT, ignoring STARTPAT ");
end
_allow_bad_message_index = 0;
if ($value$plusargs("ALLOW_BAD_MESSAGE_INDEX=%d", _allow_bad_message_index)) begin
  $display(" Found ALLOW_BAD_MESSAGE_INDEX %d", _allow_bad_message_index);
end
 _conv2d_top_gate_tessent_edt_c1_inst__chain_1_start = 330;  // 48
 _conv2d_top_gate_tessent_edt_c1_inst__chain_2_start = 282;  // 48
 _conv2d_top_gate_tessent_edt_c1_inst__chain_3_start = 235;  // 47
 _conv2d_top_gate_tessent_edt_c1_inst__chain_4_start = 188;  // 47
 _conv2d_top_gate_tessent_edt_c1_inst__chain_5_start = 141;  // 47
 _conv2d_top_gate_tessent_edt_c1_inst__chain_6_start = 94;  // 47
 _conv2d_top_gate_tessent_edt_c1_inst__chain_7_start = 47;  // 47
 _conv2d_top_gate_tessent_edt_c1_inst__chain_8_start = 0;  // 47

// read vector config file
if(_override_cfg) begin 
  _config_file = $fopen(_cfg_file_name, "r");
end
else begin
if(_change_path) begin 
  $sformat(_new_filename,"%0s/conv2d_edt_stuck_parallel.v.cfg",_new_path); 
  _config_file = $fopen(_new_filename, "r");
end
else begin
  _config_file = $fopen("conv2d_edt_stuck_parallel.v.cfg", "r");
end

end

if (_config_file == 0) begin
  $display("ERROR: Couldn't open configuration file, simulation aborted\n");
  ->before_finish;
  #0;
  $finish;
end
_fstat = 0;
if (_start_pat != -1) begin
  if (_no_setup > 0) begin
  $display("BEGIN pattern read loop  Skip test_setup\n");
  end
  else if (_in_chaintest == 0) begin
    if (_end_pat != -1) begin
    $display("BEGIN pattern read loop  Start pattern (%d) End pattern (%d)\n",
_start_pat,_end_pat);
    end
    else begin
    $display("BEGIN pattern read loop  Start pattern (%d) \n",
_start_pat);
    end
  end
  else begin
    if (_end_pat != -1) begin
    $display("BEGIN pattern read loop  Start chain pattern (%d) End chain pattern (%d)\n",
_start_pat,_end_pat);
    end
    else begin
    $display("BEGIN pattern read loop  Start chain pattern (%d)\n",
_start_pat);
    end
  end
end
else if (_end_pat != -1) begin
  if (_end_after_setup > 0) begin
  $display("BEGIN pattern read loop  End after test_setup\n");
  end
  else if (_in_chaintest == 0) begin
  $display("BEGIN pattern read loop  End pattern (%d)\n", _end_pat);
  end
  else begin
  $display("BEGIN pattern read loop  End chain pattern (%d)\n", _end_pat);
  end
end

// begin pattern read loop
while (!$feof(_config_file) && (!_end_simulation))
begin
         _fstat = $fscanf(_config_file, "%s", _vec_file_name);
         _fstat = $fscanf(_config_file, "%d", _max_index);
   if (_fstat != -1) begin
         _fstat = $fscanf(_config_file, "%d", _vec_pat_count);
         if (_fstat == -1) begin
           _vec_pat_count = -1;
         end
         // skip .vec file if _start_pat greater than this
         if ((_start_pat != -1) && !_in_range && (_vec_pat_count != -1) &&
             !_in_testsetup && !_in_chaintest &&
             ((_pat_num + _vec_pat_count) < _start_pat)) begin
           _max_index = -1;
           if (_chain_test_) begin
             _pattern_count = 0;
             _pat_num = 0;
           end
           _pat_num = _pat_num + _vec_pat_count;
           _skipped_patterns = _skipped_patterns + _vec_pat_count;
           _end_vec_file_ok = 1;
           _chain_test_ = 0;
            $display("Skipping %0s\n", _vec_file_name);
         end
         else begin
          if(_change_path) begin 
            $sformat(_new_filename,"%0s/%0s",_new_path, _vec_file_name); 
            $display("Loading %0s\n", _new_filename ); 
            $readmemb(_new_filename, mem, 0, _max_index);
         end
         else begin
           $display("Loading %0s\n", _vec_file_name);
           $readmemb(_vec_file_name, mem, 0, _max_index);
         end
           _end_vec_file_ok = 0;
         end
   end
   else begin
     _max_index = -1;
     _vec_pat_count = -1;
   end
   _scan_index = 0;
   _repeat_count_nest[0] = 0;
   _repeat_count = 0;
   _repeat_depth = 0;
   _message_index = 0;
   _save_index[0] = 0;
   _found_fail_obus =45'b000000000000000000000000000000000000000000000;
   for (_index=0; _index <= _max_index; _index = _index+1)
   begin
      vect = mem[_index];
      _exp_obus=45'bXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX;
      _msk_obus=45'b000000000000000000000000000000000000000000000;
      _MGCDFT_VECTYPE = vect[3:0];
      _pat_type = vect[6:4];
      _tp_num = vect[7];
      //    Range Check
      if ((_start_pat != -1) && ((_start_pat != 0) || (!_in_testsetup)) &&
          ((!_chain_test_)||(_chain_test_ && _in_chaintest))) begin
        if (!_chain_test_ && _in_chaintest && !_in_range && !_in_testsetup) begin
          _in_range = 1;
          _do_compare = 1;
        end
        if ((_pat_num == _start_pat) && !_in_range) begin
          _in_range = 1;
          _do_compare = 0;
          if (_in_chaintest) begin
            _pattern_count = (_pat_num - 2);
          end
          else begin
            _pattern_count = (_pat_num - 1);
          end
          if (_pattern_count < 0) begin
            _pattern_count = 0;
          end
        end
        if (_pat_num == (_start_pat + 1)) begin
          _do_compare = 1;
        end
      end

      if ((_end_pat != -1) && (_pattern_count > _end_pat) && 
          ((!_chain_test_)||(_chain_test_ && _in_chaintest))) begin
         // simulation complete, exit
         _index = _max_index + 1;
         _end_vec_file_ok = 1;
         _end_simulation = 1;
      end
      if ((_index > 0) && (_end_pat != -1) && !_chain_test_ && _in_chaintest &&
          !_run_testsetup) begin
         // simulation complete, exit
         _index = _max_index + 1;
         _end_vec_file_ok = 1;
         _end_simulation = 1;
      end
      if ((_in_range) || (_run_testsetup)) begin
      case (_pat_type)
         3'b000:  begin // end vector
            _index = _max_index + 1;
         end // end vector
         3'b001: ;// skip scan vector, handled by shift vector
         3'b010:  begin // broadside vector
            _found_fail_per_cycle = 0;
            _found_fail_obus =45'b000000000000000000000000000000000000000000000;
            if (vect[8] == 1'b1) begin
               _pattern_count = _pattern_count + 1;
               _par_shift_cnt = 0;
              if ((!_do_compare) && (_pattern_count >= _start_pat)) begin
                _do_compare = 1;
              end
              if ((_end_pat != -1) && (_pattern_count > _end_pat) && 
                  ((!_chain_test_)||(_chain_test_ && _in_chaintest))) begin
                // simulation complete, exit
                _index = _max_index + 1;
                _end_vec_file_ok = 1;
                _end_simulation = 1;
                _in_range = 0;
              end
            end
            if (vect[8] === 1'bz) begin
               _pattern_count = 0;
               _par_shift_cnt = 0;
            end
            case (_tp_num)
               1'b1: begin // timeplate 1 - gen_tp1
                  _ibus[116] = 1'b0;
                  _ibus[10] = 1'b0;
                  _ibus[1] = 1'b0;
                  _ibus[115:11] = vect[214:110];
                  _ibus[9:2] = vect[108:101];
                  _ibus[0] = vect[99];

                  #10; // 10 ns
                  _exp_obus[44:0] = vect[98:54];
                  _msk_obus[44:0] = vect[53:9];
                  #0;
                  ->compare_exp_sim_obus;
                  if ((_miscompare_limit)&&(_compare_fail>=_miscompare_limit)) begin
                    $display("ERROR: exceeded miscompare limit(%d), exiting simulation",_miscompare_limit);
                    _end_vec_file_ok = 1;
                    if (_DIAG_file_header == 1) begin
                       if (_diag_scan_header==1) begin
                         $fwrite(_diag_file, "last_pattern_applied %d\n", _pattern_count);
                       end
                       $fwrite(_diag_file, "// failing_patterns=%d simulated_patterns=%d", _fail_pattern_cnt, (_pattern_count+1));
                       $fwrite(_diag_file, " simulation_time=", $realtime, ";\n");
                       $fwrite(_diag_file, "failure_file_end\n");
                       $fclose(_diag_file);
                    end
                    ->before_finish;
                    #0;
                    $finish;
                  end

                  #10; // 20 ns
                  _ibus[116] = vect[215];
                  _ibus[10] = vect[109];
                  _ibus[1] = vect[100];

                  #10; // 30 ns
                  _ibus[116] = 1'b0;
                  _ibus[10] = 1'b0;
                  _ibus[1] = 1'b0;

                  #10; // 40 ns
               end // timeplate 1 - gen_tp1
               1'b0: begin // timeplate 2 - gen_tp1_ijtag_ctrl
                  _ibus[116] = 1'b0;
                  _ibus[10] = 1'b0;
                  _ibus[1] = 1'b0;
                  _ibus[115:11] = vect[214:110];
                  _ibus[9] = vect[108];
                  _ibus[4:2] = vect[103:101];
                  _ibus[0] = vect[99];

                  #10; // 10 ns
                  _exp_obus[44:0] = vect[98:54];
                  _msk_obus[44:0] = vect[53:9];
                  #0;
                  ->compare_exp_sim_obus;
                  if ((_miscompare_limit)&&(_compare_fail>=_miscompare_limit)) begin
                    $display("ERROR: exceeded miscompare limit(%d), exiting simulation",_miscompare_limit);
                    _end_vec_file_ok = 1;
                    if (_DIAG_file_header == 1) begin
                       if (_diag_scan_header==1) begin
                         $fwrite(_diag_file, "last_pattern_applied %d\n", _pattern_count);
                       end
                       $fwrite(_diag_file, "// failing_patterns=%d simulated_patterns=%d", _fail_pattern_cnt, (_pattern_count+1));
                       $fwrite(_diag_file, " simulation_time=", $realtime, ";\n");
                       $fwrite(_diag_file, "failure_file_end\n");
                       $fclose(_diag_file);
                    end
                    ->before_finish;
                    #0;
                    $finish;
                  end

                  #10; // 20 ns
                  _ibus[116] = vect[215];
                  _ibus[10] = vect[109];
                  _ibus[1] = vect[100];

                  #4; // 24 ns
                  _ibus[6] = vect[105];

                  #6; // 30 ns
                  _ibus[116] = 1'b0;
                  _ibus[10] = 1'b0;
                  _ibus[1] = 1'b0;

                  #9; // 39 ns
                  _ibus[8:7] = vect[107:106];
                  _ibus[5] = vect[104];

                  #1; // 40 ns
               end // timeplate 2 - gen_tp1_ijtag_ctrl
               default: begin
                  $display("ERROR: corrupt timeplate number\n");
                  ->before_finish;
                  #0;
                  $finish;
               end
            endcase // _tp_num
            _cycle_count = _cycle_count + 1;
            _par_shift_cnt = 0;
         end // broadside vector
         3'b011:  begin // shift vector for grp1
            if (vect[8] == 1'b1) begin
               _pattern_count = _pattern_count + 1;
             _par_shift_cnt = 0;
              if ((_end_pat != -1) && (_pattern_count > _end_pat) && 
                  ((!_chain_test_)||(_chain_test_ && _in_chaintest))) begin
                // simulation complete, exit
                _index = _max_index + 1;
                _end_vec_file_ok = 1;
                _end_simulation = 1;
                _in_range = 0;
              end
            end
            if (vect[8] === 1'bz) begin
               _pattern_count = 0;
             _par_shift_cnt = 0;
            end
            case (_tp_num)
               1'b1: begin // timeplate 1 - gen_tp1
                  _ibus[116] = 1'b0;
                  _ibus[10] = 1'b0;
                  _ibus[1] = 1'b0;
                  _ibus[9:2] = vect[108:101];
                  _ibus[0] = vect[99];
                  _ibus[115:11] = vect[214:110];
                  mem_vect = mem[_index+1];
                  _frc_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sibus[47:0] = mem_vect[146:99];
                  _exp_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sobus[47:0] = mem_vect[98:51];
                  _msk_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sobus[47:0] = mem_vect[50:3];
                  mem_vect = mem[_index+2];
                  _frc_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sibus[47:0] = mem_vect[146:99];
                  _exp_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sobus[47:0] = mem_vect[98:51];
                  _msk_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sobus[47:0] = mem_vect[50:3];
                  mem_vect = mem[_index+3];
                  _frc_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sibus[46:0] = mem_vect[143:97];
                  _exp_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sobus[46:0] = mem_vect[96:50];
                  _msk_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sobus[46:0] = mem_vect[49:3];
                  mem_vect = mem[_index+4];
                  _frc_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sibus[46:0] = mem_vect[143:97];
                  _exp_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sobus[46:0] = mem_vect[96:50];
                  _msk_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sobus[46:0] = mem_vect[49:3];
                  mem_vect = mem[_index+5];
                  _frc_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sibus[46:0] = mem_vect[143:97];
                  _exp_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sobus[46:0] = mem_vect[96:50];
                  _msk_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sobus[46:0] = mem_vect[49:3];
                  mem_vect = mem[_index+6];
                  _frc_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sibus[46:0] = mem_vect[143:97];
                  _exp_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sobus[46:0] = mem_vect[96:50];
                  _msk_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sobus[46:0] = mem_vect[49:3];
                  mem_vect = mem[_index+7];
                  _frc_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sibus[46:0] = mem_vect[143:97];
                  _exp_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sobus[46:0] = mem_vect[96:50];
                  _msk_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sobus[46:0] = mem_vect[49:3];
                  mem_vect = mem[_index+8];
                  _frc_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sibus[46:0] = mem_vect[143:97];
                  _exp_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sobus[46:0] = mem_vect[96:50];
                  _msk_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sobus[46:0] = mem_vect[49:3];

                  #10; // 10 ns
                  _exp_obus[44:0] = vect[98:54];
                  _msk_obus[44:0] = vect[53:9];
                  #0;
                  ->compare_exp_sim_obus;
                  if ((_miscompare_limit)&&(_compare_fail>=_miscompare_limit)) begin
                    $display("ERROR: exceeded miscompare limit(%d), exiting simulation",_miscompare_limit);
                    _end_vec_file_ok = 1;
                    if (_DIAG_file_header == 1) begin
                       if (_diag_scan_header==1) begin
                         $fwrite(_diag_file, "last_pattern_applied %d\n", _pattern_count);
                       end
                       $fwrite(_diag_file, "// failing_patterns=%d simulated_patterns=%d", _fail_pattern_cnt, (_pattern_count+1));
                       $fwrite(_diag_file, " simulation_time=", $realtime, ";\n");
                       $fwrite(_diag_file, "failure_file_end\n");
                       $fclose(_diag_file);
                    end
                    ->before_finish;
                    #0;
                    $finish;
                  end
                  #0;
                  -> compare_exp_sim_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sobus;
                  if ((_miscompare_limit)&&(_compare_fail>=_miscompare_limit)) begin
                    $display("ERROR: exceeded miscompare limit(%d), exiting simulation",_miscompare_limit);
                    _end_vec_file_ok = 1;
                    if (_DIAG_file_header == 1) begin
                       if (_diag_scan_header==1) begin
                         $fwrite(_diag_file, "last_pattern_applied %d\n", _pattern_count);
                       end
                       $fwrite(_diag_file, "// failing_patterns=%d simulated_patterns=%d", _fail_pattern_cnt, (_pattern_count+1));
                       $fwrite(_diag_file, " simulation_time=", $realtime, ";\n");
                       $fwrite(_diag_file, "failure_file_end\n");
                       $fclose(_diag_file);
                    end
                    ->before_finish;
                    #0;
                    $finish;
                  end
                  #0;
                  -> compare_exp_sim_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sobus;
                  if ((_miscompare_limit)&&(_compare_fail>=_miscompare_limit)) begin
                    $display("ERROR: exceeded miscompare limit(%d), exiting simulation",_miscompare_limit);
                    _end_vec_file_ok = 1;
                    if (_DIAG_file_header == 1) begin
                       if (_diag_scan_header==1) begin
                         $fwrite(_diag_file, "last_pattern_applied %d\n", _pattern_count);
                       end
                       $fwrite(_diag_file, "// failing_patterns=%d simulated_patterns=%d", _fail_pattern_cnt, (_pattern_count+1));
                       $fwrite(_diag_file, " simulation_time=", $realtime, ";\n");
                       $fwrite(_diag_file, "failure_file_end\n");
                       $fclose(_diag_file);
                    end
                    ->before_finish;
                    #0;
                    $finish;
                  end
                  #0;
                  -> compare_exp_sim_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sobus;
                  if ((_miscompare_limit)&&(_compare_fail>=_miscompare_limit)) begin
                    $display("ERROR: exceeded miscompare limit(%d), exiting simulation",_miscompare_limit);
                    _end_vec_file_ok = 1;
                    if (_DIAG_file_header == 1) begin
                       if (_diag_scan_header==1) begin
                         $fwrite(_diag_file, "last_pattern_applied %d\n", _pattern_count);
                       end
                       $fwrite(_diag_file, "// failing_patterns=%d simulated_patterns=%d", _fail_pattern_cnt, (_pattern_count+1));
                       $fwrite(_diag_file, " simulation_time=", $realtime, ";\n");
                       $fwrite(_diag_file, "failure_file_end\n");
                       $fclose(_diag_file);
                    end
                    ->before_finish;
                    #0;
                    $finish;
                  end
                  #0;
                  -> compare_exp_sim_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sobus;
                  if ((_miscompare_limit)&&(_compare_fail>=_miscompare_limit)) begin
                    $display("ERROR: exceeded miscompare limit(%d), exiting simulation",_miscompare_limit);
                    _end_vec_file_ok = 1;
                    if (_DIAG_file_header == 1) begin
                       if (_diag_scan_header==1) begin
                         $fwrite(_diag_file, "last_pattern_applied %d\n", _pattern_count);
                       end
                       $fwrite(_diag_file, "// failing_patterns=%d simulated_patterns=%d", _fail_pattern_cnt, (_pattern_count+1));
                       $fwrite(_diag_file, " simulation_time=", $realtime, ";\n");
                       $fwrite(_diag_file, "failure_file_end\n");
                       $fclose(_diag_file);
                    end
                    ->before_finish;
                    #0;
                    $finish;
                  end
                  #0;
                  -> compare_exp_sim_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sobus;
                  if ((_miscompare_limit)&&(_compare_fail>=_miscompare_limit)) begin
                    $display("ERROR: exceeded miscompare limit(%d), exiting simulation",_miscompare_limit);
                    _end_vec_file_ok = 1;
                    if (_DIAG_file_header == 1) begin
                       if (_diag_scan_header==1) begin
                         $fwrite(_diag_file, "last_pattern_applied %d\n", _pattern_count);
                       end
                       $fwrite(_diag_file, "// failing_patterns=%d simulated_patterns=%d", _fail_pattern_cnt, (_pattern_count+1));
                       $fwrite(_diag_file, " simulation_time=", $realtime, ";\n");
                       $fwrite(_diag_file, "failure_file_end\n");
                       $fclose(_diag_file);
                    end
                    ->before_finish;
                    #0;
                    $finish;
                  end
                  #0;
                  -> compare_exp_sim_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sobus;
                  if ((_miscompare_limit)&&(_compare_fail>=_miscompare_limit)) begin
                    $display("ERROR: exceeded miscompare limit(%d), exiting simulation",_miscompare_limit);
                    _end_vec_file_ok = 1;
                    if (_DIAG_file_header == 1) begin
                       if (_diag_scan_header==1) begin
                         $fwrite(_diag_file, "last_pattern_applied %d\n", _pattern_count);
                       end
                       $fwrite(_diag_file, "// failing_patterns=%d simulated_patterns=%d", _fail_pattern_cnt, (_pattern_count+1));
                       $fwrite(_diag_file, " simulation_time=", $realtime, ";\n");
                       $fwrite(_diag_file, "failure_file_end\n");
                       $fclose(_diag_file);
                    end
                    ->before_finish;
                    #0;
                    $finish;
                  end
                  #0;
                  -> compare_exp_sim_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sobus;
                  if ((_miscompare_limit)&&(_compare_fail>=_miscompare_limit)) begin
                    $display("ERROR: exceeded miscompare limit(%d), exiting simulation",_miscompare_limit);
                    _end_vec_file_ok = 1;
                    if (_DIAG_file_header == 1) begin
                       if (_diag_scan_header==1) begin
                         $fwrite(_diag_file, "last_pattern_applied %d\n", _pattern_count);
                       end
                       $fwrite(_diag_file, "// failing_patterns=%d simulated_patterns=%d", _fail_pattern_cnt, (_pattern_count+1));
                       $fwrite(_diag_file, " simulation_time=", $realtime, ";\n");
                       $fwrite(_diag_file, "failure_file_end\n");
                       $fclose(_diag_file);
                    end
                    ->before_finish;
                    #0;
                    $finish;
                  end
                  #0;
                  -> compare_exp_sim_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sobus;
                  if ((_miscompare_limit)&&(_compare_fail>=_miscompare_limit)) begin
                    $display("ERROR: exceeded miscompare limit(%d), exiting simulation",_miscompare_limit);
                    _end_vec_file_ok = 1;
                    if (_DIAG_file_header == 1) begin
                       if (_diag_scan_header==1) begin
                         $fwrite(_diag_file, "last_pattern_applied %d\n", _pattern_count);
                       end
                       $fwrite(_diag_file, "// failing_patterns=%d simulated_patterns=%d", _fail_pattern_cnt, (_pattern_count+1));
                       $fwrite(_diag_file, " simulation_time=", $realtime, ";\n");
                       $fwrite(_diag_file, "failure_file_end\n");
                       $fclose(_diag_file);
                    end
                    ->before_finish;
                    #0;
                    $finish;
                  end

                  #1; // 11 ns
                  -> force_frc_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sibus;
                  -> force_frc_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sibus;
                  -> force_frc_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sibus;
                  -> force_frc_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sibus;
                  -> force_frc_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sibus;
                  -> force_frc_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sibus;
                  -> force_frc_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sibus;
                  -> force_frc_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sibus;

                  #9; // 20 ns
                  _ibus[116] = vect[215];
                  _ibus[10] = vect[109];
                  _ibus[1] = vect[100];

                  #10; // 30 ns
                  _ibus[116] = 1'b0;
                  _ibus[10] = 1'b0;
                  _ibus[1] = 1'b0;

                  #10; // 40 ns
                  -> release_frc_conv2d_top_gate_tessent_edt_c1_inst__chain_1_sibus;
                  -> release_frc_conv2d_top_gate_tessent_edt_c1_inst__chain_2_sibus;
                  -> release_frc_conv2d_top_gate_tessent_edt_c1_inst__chain_3_sibus;
                  -> release_frc_conv2d_top_gate_tessent_edt_c1_inst__chain_4_sibus;
                  -> release_frc_conv2d_top_gate_tessent_edt_c1_inst__chain_5_sibus;
                  -> release_frc_conv2d_top_gate_tessent_edt_c1_inst__chain_6_sibus;
                  -> release_frc_conv2d_top_gate_tessent_edt_c1_inst__chain_7_sibus;
                  -> release_frc_conv2d_top_gate_tessent_edt_c1_inst__chain_8_sibus;
                  #0;
                  _index = _index + 8;
               end // timeplate 1 - gen_tp1
               default: begin
                  $display("ERROR: corrupt timeplate number\n");
                  ->before_finish;
                  #0;
                  $finish;
               end
            endcase // _tp_num
            _cycle_count = _cycle_count + 1;
            _par_shift_cnt = _par_shift_cnt + 1;
         end // shift vector
         3'b100:  begin // status message vector
            _message_index = vect[38:7];
            case (_message_index)
               0: begin
                  $display("Begin chain test\n");
                 _chain_test_ = 1;
                  _diag_chain_header = 0;
               end
               1: begin
                 _chain_test_ = 0;
                  if (_diag_chain_header) begin
                    $fwrite(_diag_file, "last_pattern_applied %d\n", _pattern_count);
                  end
                  _diag_scan_header = 0;
                  if ((_start_pat > -1) || (_end_pat > -1)) begin
                    if (_pat_num > -1) begin
                        $display("Simulated chain pattern %d\n",_pat_num);
                    end
                  end
                  _pat_num = -1;
                  _pattern_count = 0;
                  $display("End chain test\n");
               end
               2: begin
                  $display("Status update: simulated through pattern %d\n",_pattern_count);
               end
               3: begin
                  _end_vec_file_ok = 1;
                  if ((_start_pat > -1) || (_end_pat > -1)) begin
                    if (_pat_num > -1) begin
                      if (!_chain_test_) begin
                        $display("Simulated pattern %d\n",_pat_num);
                      end
                    end
                  end
               end
               4: begin // start of atpg pattern
                  if ((_start_pat > -1) || (_end_pat > -1)) begin
                    if (_pat_num > -1) begin
                      if (_chain_test_) begin
                        $display("Simulated chain pattern %d\n",_pat_num);
                      end
                      else begin
                        $display("Simulated pattern %d\n",_pat_num);
                      end
                    end
                  end
                  _pat_num = _pat_num + 1;
                  _run_testsetup  = 0;
                  _in_testsetup  = 0;
                  if (_end_after_setup  > 0) begin
                    //simulation complete, exit
                    _index = _max_index + 1;
                    _end_vec_file_ok = 1;
                    _end_simulation = 1;
                    _in_range = 0;
                  end
               end
               20: begin
                  if (_found_fail_obus[1] === 1'b1) begin
                    $display($realtime, "ns: Previous scan out : pin ijtag_so , ICL register = conv2d_top_gate_tessent_sib_sri_inst.sib ");
                  end
               end
               21: begin
                  if (_found_fail_obus[1] === 1'b1) begin
                    $display($realtime, "ns: Previous scan out : pin ijtag_so , ICL register = conv2d_top_gate_tessent_sib_edt_inst.sib ");
                  end
               end
               22: begin
                  if (_found_fail_obus[1] === 1'b1) begin
                    $display($realtime, "ns: Previous scan out : pin ijtag_so , ICL register = conv2d_top_gate_tessent_edt_c1_tdr_inst.tdr[0] ");
                  end
               end
               default: begin
                  $display("ERROR: corrupt message index\n");
                  if (_allow_bad_message_index != 1) begin
                     ->before_finish;
                     #0;
                     $finish;
                  end
               end
            endcase // _message_index
         end
         default: begin
            $display("ERROR: corrupt vector number\n");
            ->before_finish;
            #0;
            $finish;
         end
      endcase
   end // if in_range
      else begin
      case (_pat_type)  // _pat_type = vect[6:4]; 
         3'b011:  begin // shift vector for grp1
                  _index = _index + 8;
         end // shift vector
         3'b100:  begin // status message vector
            _message_index = vect[38:7];
            case (_message_index)
               0: begin
                  _chain_test_ = 1;
                  _diag_chain_header = 0;
               end
               1: begin
                  if (_pat_num > -1) begin
                    $display("Skipped chain pattern %d\n",_pat_num);
                  end
                  _chain_test_ = 0;
                  _pat_num = -1;
                  $display("End chain test\n");
               end
               3: begin 
                  _end_vec_file_ok = 1;
                  if (_pat_num > -1) begin
                    if (!_chain_test_) begin
                      $display("Skipped pattern %d\n",_pat_num);
                    end
                  end
               end
               4: begin // start of atpg pattern
                  if (_pat_num > -1) begin
                    if (!_chain_test_) begin
                      _skipped_patterns = _skipped_patterns + 1;
                    end
                  end
                  if (_pat_num > -1) begin
                    if (_chain_test_) begin
                      $display("Skipped chain pattern %d\n",_pat_num);
                    end
                    else begin
                      $display("Skipped pattern %d\n",_pat_num);
                    end
                  end
                  _pat_num = _pat_num + 1;
                  _run_testsetup  = 0;
                  _in_testsetup  = 0;
                  if (_end_after_setup  > 0) begin
                    //simulation complete, exit
                    _index = _max_index + 1;
                    _end_vec_file_ok = 1;
                    _end_simulation = 1;
                    _in_range = 0;
                  end
               end
               default: begin
                  // Skip
               end
            endcase // _message_index
         end
         default: begin
            // Skip
         end
      endcase
      end // else !_in_range
   end // index loop
end // file_cnt loop

if (_save_state == 1) begin
  #1;
  mgcdft_save_signal = 1'b1;
//  $display("Writing checkpoint conv2d_edt_stuck_parallel.v.dat");
//  $save("conv2d_edt_stuck_parallel.v.dat");
  if (_in_restart == 2) begin
    _in_restart = 1;
  end
  #1;
  $stop;
end
end
end  // while _in_restart
 if (_DIAG_file_header == 1) begin
    if (_diag_scan_header==1) begin
      $fwrite(_diag_file, "last_pattern_applied %d\n", _pattern_count);
    end
    $fwrite(_diag_file, "// failing_patterns=%d simulated_patterns=%d", _fail_pattern_cnt, (_pattern_count+1));
    $fwrite(_diag_file, " simulation_time=", $realtime, ";\n");
    $fwrite(_diag_file, "failure_file_end\n");
    $fclose(_diag_file);
 end


#1;
if (_end_vec_file_ok == 0) begin
  $display("ERROR: Pattern file corrupted, simulation aborted\n");
end
if ((_end_vec_file_ok) && (_compare_fail == 0)) begin
   $display("No error between simulated and expected patterns\n");
end

if (_compare_fail != 0) begin
   $display("Error between simulated and expected patterns\n");
end

#1;
->before_finish;
#0;
$finish;
end
endmodule
