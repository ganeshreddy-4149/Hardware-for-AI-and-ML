//--------------------------------------------------------------------------------
//
//  Unpublished work. Copyright 2026 Siemens
//
//  This material contains trade secrets or otherwise confidential 
//  information owned by Siemens Industry Software Inc. or its affiliates 
//  (collectively, SISW), or its licensors. Access to and use of this 
//  information is strictly limited as set forth in the Customer's 
//  applicable agreements with SISW.
//
//--------------------------------------------------------------------------------
//  File created by: Tessent Shell
//          Version: 2026.1-p1
//       Created on: Mon Nov 30 22:59:44 PST 2026
//
//       IP version: 8
//--------------------------------------------------------------------------------


module conv2d_top_gate_tessent_edt_c1_decompressor (
   input  wire       edt_clock,
   input  wire       edt_update,
   input  wire       edt_channels_in,
   output reg  [7:0] edt_scan_in
);
   reg    [9:0] lfsm_vec;
   reg    [9:0] lfsm_vec_lockup;

   // synopsys sync_set_reset edt_update
   always @(posedge edt_clock)
   begin : lfsm
      if (edt_update == 1'b1) begin
         lfsm_vec <= 10'b0000000000;
      end
      else begin
         lfsm_vec[0] <= lfsm_vec[1];
         lfsm_vec[1] <= lfsm_vec[2] ^ edt_channels_in;
         lfsm_vec[2] <= lfsm_vec[3];
         lfsm_vec[3] <= lfsm_vec[4] ^ edt_channels_in;
         lfsm_vec[4] <= lfsm_vec[5] ^ lfsm_vec[3];
         lfsm_vec[5] <= lfsm_vec[6] ^ edt_channels_in;
         lfsm_vec[6] <= lfsm_vec[7] ^ lfsm_vec[1];
         lfsm_vec[7] <= lfsm_vec[8] ^ edt_channels_in;
         lfsm_vec[8] <= lfsm_vec[9] ^ lfsm_vec[2];
         lfsm_vec[9] <= lfsm_vec[0] ^ edt_channels_in;
      end
   end

   always @(negedge edt_clock)
   begin : lockup_cells
      lfsm_vec_lockup <= lfsm_vec;
   end

   always @(lfsm_vec_lockup)
   begin : phase_shifter
      edt_scan_in[0] = lfsm_vec_lockup[0] ^ lfsm_vec_lockup[4] ^ lfsm_vec_lockup[5];
      edt_scan_in[1] = lfsm_vec_lockup[1] ^ lfsm_vec_lockup[6] ^ lfsm_vec_lockup[8];
      edt_scan_in[2] = lfsm_vec_lockup[3] ^ lfsm_vec_lockup[7] ^ lfsm_vec_lockup[9];
      edt_scan_in[3] = lfsm_vec_lockup[0] ^ lfsm_vec_lockup[8] ^ lfsm_vec_lockup[9];
      edt_scan_in[4] = lfsm_vec_lockup[3] ^ lfsm_vec_lockup[5] ^ lfsm_vec_lockup[7];
      edt_scan_in[5] = lfsm_vec_lockup[2] ^ lfsm_vec_lockup[8] ^ lfsm_vec_lockup[9];
      edt_scan_in[6] = lfsm_vec_lockup[2] ^ lfsm_vec_lockup[3] ^ lfsm_vec_lockup[7];
      edt_scan_in[7] = lfsm_vec_lockup[1] ^ lfsm_vec_lockup[4] ^ lfsm_vec_lockup[6];
   end

endmodule


module conv2d_top_gate_tessent_edt_c1_onehot_decoder_4_to_8 (
   input  wire [3:0] encoded_masks,
   output reg  [7:0] decoded_masks
);
   always @(encoded_masks)
   begin
      case (encoded_masks)
         4'b0000: decoded_masks = 8'b00000000;
         4'b0001: decoded_masks = 8'b00000001;
         4'b0010: decoded_masks = 8'b00000010;
         4'b0011: decoded_masks = 8'b00000100;
         4'b0100: decoded_masks = 8'b00001000;
         4'b0101: decoded_masks = 8'b00010000;
         4'b0110: decoded_masks = 8'b00100000;
         4'b0111: decoded_masks = 8'b01000000;
         4'b1000: decoded_masks = 8'b10000000;
         default: decoded_masks = 8'b11111111;
      endcase
   end
endmodule


module conv2d_top_gate_tessent_edt_c1_xor_decoder (
   input  wire [5:0] encoded_masks,
   output wire [7:0] decoded_masks_0
);
   assign decoded_masks_0[0] = encoded_masks[0] ^ encoded_masks[1] ^ encoded_masks[2];
   assign decoded_masks_0[1] = encoded_masks[0] ^ encoded_masks[1] ^ encoded_masks[3];
   assign decoded_masks_0[2] = encoded_masks[0] ^ encoded_masks[1] ^ encoded_masks[4];
   assign decoded_masks_0[3] = encoded_masks[0] ^ encoded_masks[1] ^ encoded_masks[5];
   assign decoded_masks_0[4] = encoded_masks[0] ^ encoded_masks[2] ^ encoded_masks[3];
   assign decoded_masks_0[5] = encoded_masks[1] ^ encoded_masks[2] ^ encoded_masks[3];
   assign decoded_masks_0[6] = encoded_masks[2] ^ encoded_masks[4] ^ encoded_masks[5];
   assign decoded_masks_0[7] = encoded_masks[3] ^ encoded_masks[4] ^ encoded_masks[5];

endmodule


module conv2d_top_gate_tessent_edt_c1_controller (
   input  wire       edt_clock,
   input  wire       edt_update,
   input  wire       edt_channels_in,
   output wire       edt_channels_out_from_controller,
   output wire [7:0] masks_for_compactor_0
);
   reg    [6:0] masks_shift_reg_0;
   reg    [6:0] masks_hold_reg_0;
   wire         control_bit;
   wire   [3:0] onehot_encoded_masks_0;
   wire   [5:0] xor_encoded_masks;
   wire   [7:0] onehot_decoded_masks_0;
   wire   [7:0] xor_decoded_masks_0;
   wire         masks_shift_reg_sync_reset;

   assign masks_shift_reg_sync_reset = edt_update;

   // synopsys sync_set_reset masks_shift_reg_sync_reset
   always @(posedge edt_clock)
   begin : shift_masks_regs
      if (masks_shift_reg_sync_reset == 1'b1) begin
         masks_shift_reg_0 <= 7'b0000000;
      end
      else begin
         masks_shift_reg_0 <= {edt_channels_in, masks_shift_reg_0[6:1]};
      end
   end

   always @(posedge edt_clock)
   begin : update_masks_regs
      if (edt_update == 1'b1) begin
         masks_hold_reg_0 <= masks_shift_reg_0;
      end
   end

   assign edt_channels_out_from_controller = masks_shift_reg_0[0];

   assign control_bit = masks_hold_reg_0[6];

   assign xor_encoded_masks = {masks_hold_reg_0[0], masks_hold_reg_0[1], masks_hold_reg_0[2], 
                               masks_hold_reg_0[3], masks_hold_reg_0[4], masks_hold_reg_0[5]};

   assign onehot_encoded_masks_0 = {masks_hold_reg_0[5], masks_hold_reg_0[4], masks_hold_reg_0[3], 
                                    masks_hold_reg_0[2]};

   conv2d_top_gate_tessent_edt_c1_xor_decoder xor_decoder (
      .encoded_masks(xor_encoded_masks),
      .decoded_masks_0(xor_decoded_masks_0));

   conv2d_top_gate_tessent_edt_c1_onehot_decoder_4_to_8 decoder1 (.encoded_masks(onehot_encoded_masks_0),
                                                                  .decoded_masks(onehot_decoded_masks_0));

   assign masks_for_compactor_0 = control_bit ? onehot_decoded_masks_0 : xor_decoded_masks_0;
endmodule


module conv2d_top_gate_tessent_edt_c1_spatial_compactor_8_w_output_lockup (
   input  wire       edt_clock,
   input  wire [7:0] multi_bit_input,
   output reg        single_bit_output
);
   reg    [3:0] level1;
   reg    [1:0] level2;
   reg          level3_pipelined;

   always @(multi_bit_input)
   begin : compact8_level1
      level1[0] = multi_bit_input[0] ^ multi_bit_input[1];
      level1[1] = multi_bit_input[2] ^ multi_bit_input[3];
      level1[2] = multi_bit_input[4] ^ multi_bit_input[5];
      level1[3] = multi_bit_input[6] ^ multi_bit_input[7];
   end

   always @(level1)
   begin : compact8_level2
      level2[0] = level1[0] ^ level1[1];
      level2[1] = level1[2] ^ level1[3];
   end

   always @(posedge edt_clock)
   begin : compact8_level3_pipelined
      level3_pipelined <= level2[0] ^ level2[1];
   end

   always @(negedge edt_clock)
   begin : compact8_level3_lockup
      single_bit_output <= level3_pipelined;
   end

endmodule


module conv2d_top_gate_tessent_edt_c1_compactor (
   input  wire       edt_clock,
   input  wire [7:0] edt_scan_out,
   input  wire [7:0] masks_for_compactor_0,
   output wire       edt_channels_out
);
   wire   [7:0] masked_scan_outputs_0;

   assign masked_scan_outputs_0 = edt_scan_out[7:0] & masks_for_compactor_0;

   conv2d_top_gate_tessent_edt_c1_spatial_compactor_8_w_output_lockup compactor1 (
      .edt_clock(edt_clock),
      .multi_bit_input(masked_scan_outputs_0),
      .single_bit_output(edt_channels_out));
endmodule


module conv2d_top_gate_tessent_edt_c1_bypass_logic (
   input  wire       edt_bypass,
   input  wire       edt_channels_in,
   output wire       edt_channels_out,
   output wire [7:0] edt_scan_in,
   input  wire [7:0] edt_scan_out,
   input  wire [7:0] edt_bypass_in,
   input  wire       edt_bypass_out
);

   conv2d_top_gate_tessent_mux2 tessent_persistent_cell_edt_scan_in_mux_0 (
      .a(edt_bypass_in[0]),
      .b(edt_channels_in),
      .s(edt_bypass),
      .y(edt_scan_in[0]));
   conv2d_top_gate_tessent_mux2 tessent_persistent_cell_edt_scan_in_mux_1 (
      .a(edt_bypass_in[1]),
      .b(edt_scan_out[0]),
      .s(edt_bypass),
      .y(edt_scan_in[1]));
   conv2d_top_gate_tessent_mux2 tessent_persistent_cell_edt_scan_in_mux_2 (
      .a(edt_bypass_in[2]),
      .b(edt_scan_out[1]),
      .s(edt_bypass),
      .y(edt_scan_in[2]));
   conv2d_top_gate_tessent_mux2 tessent_persistent_cell_edt_scan_in_mux_3 (
      .a(edt_bypass_in[3]),
      .b(edt_scan_out[2]),
      .s(edt_bypass),
      .y(edt_scan_in[3]));
   conv2d_top_gate_tessent_mux2 tessent_persistent_cell_edt_scan_in_mux_4 (
      .a(edt_bypass_in[4]),
      .b(edt_scan_out[3]),
      .s(edt_bypass),
      .y(edt_scan_in[4]));
   conv2d_top_gate_tessent_mux2 tessent_persistent_cell_edt_scan_in_mux_5 (
      .a(edt_bypass_in[5]),
      .b(edt_scan_out[4]),
      .s(edt_bypass),
      .y(edt_scan_in[5]));
   conv2d_top_gate_tessent_mux2 tessent_persistent_cell_edt_scan_in_mux_6 (
      .a(edt_bypass_in[6]),
      .b(edt_scan_out[5]),
      .s(edt_bypass),
      .y(edt_scan_in[6]));
   conv2d_top_gate_tessent_mux2 tessent_persistent_cell_edt_scan_in_mux_7 (
      .a(edt_bypass_in[7]),
      .b(edt_scan_out[6]),
      .s(edt_bypass),
      .y(edt_scan_in[7]));
   conv2d_top_gate_tessent_mux2 tessent_persistent_cell_edt_channels_out_mux (
      .a(edt_bypass_out),
      .b(edt_scan_out[7]),
      .s(edt_bypass),
      .y(edt_channels_out));
endmodule


module conv2d_top_gate_tessent_edt_c1 (
   input  wire       edt_clock,
   input  wire       edt_update,
   input  wire       edt_bypass,
   input  wire       edt_channels_in,
   output wire       edt_channels_out,
   output wire [7:0] edt_scan_in,
   input  wire [7:0] edt_scan_out
);
   wire   [7:0] edt_bypass_in;
   wire         edt_bypass_out;
   wire   [7:0] masks_for_compactor_0;
   wire         edt_channels_out_from_controller;
   wire         edt_clock_buf_out;
   wire         edt_update_buf_out;
   wire         edt_bypass_buf_out;
   wire         edt_channels_in_buf_out;
   wire         edt_channels_out_buf_in;
   wire   [7:0] edt_scan_in_buf_in;
   wire   [7:0] edt_scan_out_buf_out;

   conv2d_top_gate_tessent_clk_buf tessent_persistent_cell_edt_clock_buf (.a(edt_clock),
                                                                          .y(edt_clock_buf_out));
   conv2d_top_gate_tessent_buf tessent_persistent_cell_edt_update_buf (.a(edt_update),
                                                                       .y(edt_update_buf_out));
   conv2d_top_gate_tessent_buf tessent_persistent_cell_edt_bypass_buf (.a(edt_bypass),
                                                                       .y(edt_bypass_buf_out));

   conv2d_top_gate_tessent_buf tessent_persistent_cell_edt_channels_in_0_buf (.a(edt_channels_in),
                                                                              .y(edt_channels_in_buf_out));

   conv2d_top_gate_tessent_buf tessent_persistent_cell_edt_channels_out_0_buf (.a(edt_channels_out_buf_in),
                                                                               .y(edt_channels_out));

   conv2d_top_gate_tessent_buf tessent_persistent_cell_edt_scan_in_0_buf (.a(edt_scan_in_buf_in[0]),
                                                                          .y(edt_scan_in[0]));
   conv2d_top_gate_tessent_buf tessent_persistent_cell_edt_scan_in_1_buf (.a(edt_scan_in_buf_in[1]),
                                                                          .y(edt_scan_in[1]));
   conv2d_top_gate_tessent_buf tessent_persistent_cell_edt_scan_in_2_buf (.a(edt_scan_in_buf_in[2]),
                                                                          .y(edt_scan_in[2]));
   conv2d_top_gate_tessent_buf tessent_persistent_cell_edt_scan_in_3_buf (.a(edt_scan_in_buf_in[3]),
                                                                          .y(edt_scan_in[3]));
   conv2d_top_gate_tessent_buf tessent_persistent_cell_edt_scan_in_4_buf (.a(edt_scan_in_buf_in[4]),
                                                                          .y(edt_scan_in[4]));
   conv2d_top_gate_tessent_buf tessent_persistent_cell_edt_scan_in_5_buf (.a(edt_scan_in_buf_in[5]),
                                                                          .y(edt_scan_in[5]));
   conv2d_top_gate_tessent_buf tessent_persistent_cell_edt_scan_in_6_buf (.a(edt_scan_in_buf_in[6]),
                                                                          .y(edt_scan_in[6]));
   conv2d_top_gate_tessent_buf tessent_persistent_cell_edt_scan_in_7_buf (.a(edt_scan_in_buf_in[7]),
                                                                          .y(edt_scan_in[7]));

   conv2d_top_gate_tessent_buf tessent_persistent_cell_edt_scan_out_0_buf (.a(edt_scan_out[0]),
                                                                           .y(edt_scan_out_buf_out[0]));
   conv2d_top_gate_tessent_buf tessent_persistent_cell_edt_scan_out_1_buf (.a(edt_scan_out[1]),
                                                                           .y(edt_scan_out_buf_out[1]));
   conv2d_top_gate_tessent_buf tessent_persistent_cell_edt_scan_out_2_buf (.a(edt_scan_out[2]),
                                                                           .y(edt_scan_out_buf_out[2]));
   conv2d_top_gate_tessent_buf tessent_persistent_cell_edt_scan_out_3_buf (.a(edt_scan_out[3]),
                                                                           .y(edt_scan_out_buf_out[3]));
   conv2d_top_gate_tessent_buf tessent_persistent_cell_edt_scan_out_4_buf (.a(edt_scan_out[4]),
                                                                           .y(edt_scan_out_buf_out[4]));
   conv2d_top_gate_tessent_buf tessent_persistent_cell_edt_scan_out_5_buf (.a(edt_scan_out[5]),
                                                                           .y(edt_scan_out_buf_out[5]));
   conv2d_top_gate_tessent_buf tessent_persistent_cell_edt_scan_out_6_buf (.a(edt_scan_out[6]),
                                                                           .y(edt_scan_out_buf_out[6]));
   conv2d_top_gate_tessent_buf tessent_persistent_cell_edt_scan_out_7_buf (.a(edt_scan_out[7]),
                                                                           .y(edt_scan_out_buf_out[7]));

   conv2d_top_gate_tessent_edt_c1_decompressor conv2d_top_gate_tessent_edt_c1_decompressor_i (
      .edt_clock(edt_clock_buf_out),
      .edt_update(edt_update_buf_out),
      .edt_channels_in(edt_channels_out_from_controller),
      .edt_scan_in(edt_bypass_in));

   conv2d_top_gate_tessent_edt_c1_compactor conv2d_top_gate_tessent_edt_c1_compactor_i (
      .edt_clock(edt_clock_buf_out),
      .edt_scan_out(edt_scan_out_buf_out),
      .masks_for_compactor_0(masks_for_compactor_0),
      .edt_channels_out(edt_bypass_out));

   conv2d_top_gate_tessent_edt_c1_controller conv2d_top_gate_tessent_edt_c1_controller_i (
      .edt_clock(edt_clock_buf_out),
      .edt_update(edt_update_buf_out),
      .edt_channels_in(edt_channels_in_buf_out),
      .edt_channels_out_from_controller(edt_channels_out_from_controller),
      .masks_for_compactor_0(masks_for_compactor_0));

   conv2d_top_gate_tessent_edt_c1_bypass_logic conv2d_top_gate_tessent_edt_c1_bypass_logic_i (
      .edt_bypass(edt_bypass_buf_out),
      .edt_channels_in(edt_channels_in_buf_out),
      .edt_channels_out(edt_channels_out_buf_in),
      .edt_scan_in(edt_scan_in_buf_in),
      .edt_scan_out(edt_scan_out_buf_out),
      .edt_bypass_in(edt_bypass_in),
      .edt_bypass_out(edt_bypass_out));
endmodule


