module mac_array (
	clk,
	rst,
	en,
	a0,
	a1,
	a2,
	a3,
	a4,
	a5,
	a6,
	a7,
	a8,
	b0,
	b1,
	b2,
	b3,
	b4,
	b5,
	b6,
	b7,
	b8,
	acc_out
);
	input wire clk;
	input wire rst;
	input wire en;
	input wire signed [7:0] a0;
	input wire signed [7:0] a1;
	input wire signed [7:0] a2;
	input wire signed [7:0] a3;
	input wire signed [7:0] a4;
	input wire signed [7:0] a5;
	input wire signed [7:0] a6;
	input wire signed [7:0] a7;
	input wire signed [7:0] a8;
	input wire signed [7:0] b0;
	input wire signed [7:0] b1;
	input wire signed [7:0] b2;
	input wire signed [7:0] b3;
	input wire signed [7:0] b4;
	input wire signed [7:0] b5;
	input wire signed [7:0] b6;
	input wire signed [7:0] b7;
	input wire signed [7:0] b8;
	output reg signed [31:0] acc_out;
	wire signed [15:0] p0;
	wire signed [15:0] p1;
	wire signed [15:0] p2;
	wire signed [15:0] p3;
	wire signed [15:0] p4;
	wire signed [15:0] p5;
	wire signed [15:0] p6;
	wire signed [15:0] p7;
	wire signed [15:0] p8;
	assign p0 = $signed(a0) * $signed(b0);
	assign p1 = $signed(a1) * $signed(b1);
	assign p2 = $signed(a2) * $signed(b2);
	assign p3 = $signed(a3) * $signed(b3);
	assign p4 = $signed(a4) * $signed(b4);
	assign p5 = $signed(a5) * $signed(b5);
	assign p6 = $signed(a6) * $signed(b6);
	assign p7 = $signed(a7) * $signed(b7);
	assign p8 = $signed(a8) * $signed(b8);
	always @(posedge clk)
		if (rst)
			acc_out <= 32'sd0;
		else if (en)
			acc_out <= ((((((({{16 {p0[15]}}, p0} + {{16 {p1[15]}}, p1}) + {{16 {p2[15]}}, p2}) + {{16 {p3[15]}}, p3}) + {{16 {p4[15]}}, p4}) + {{16 {p5[15]}}, p5}) + {{16 {p6[15]}}, p6}) + {{16 {p7[15]}}, p7}) + {{16 {p8[15]}}, p8};
endmodule
module requantizer (
	clk,
	rst,
	valid_in,
	in_data,
	shift,
	out_data
);
	input wire clk;
	input wire rst;
	input wire valid_in;
	input wire signed [31:0] in_data;
	input wire [4:0] shift;
	output reg signed [7:0] out_data;
	wire signed [31:0] shifted;
	assign shifted = in_data >>> shift;
	always @(posedge clk)
		if (rst)
			out_data <= 8'sd0;
		else if (valid_in) begin
			if (shifted > 32'sd127)
				out_data <= 8'sd127;
			else if (shifted < -32'sd128)
				out_data <= -8'sd128;
			else
				out_data <= shifted[7:0];
		end
endmodule
module axil_regmap_ref (
	clk,
	rst,
	s_axil_awaddr,
	s_axil_awvalid,
	s_axil_awready,
	s_axil_wdata,
	s_axil_wstrb,
	s_axil_wvalid,
	s_axil_wready,
	s_axil_bresp,
	s_axil_bvalid,
	s_axil_bready,
	s_axil_araddr,
	s_axil_arvalid,
	s_axil_arready,
	s_axil_rdata,
	s_axil_rresp,
	s_axil_rvalid,
	s_axil_rready
);
	input wire clk;
	input wire rst;
	input wire [31:0] s_axil_awaddr;
	input wire s_axil_awvalid;
	output wire s_axil_awready;
	input wire [31:0] s_axil_wdata;
	input wire [3:0] s_axil_wstrb;
	input wire s_axil_wvalid;
	output wire s_axil_wready;
	output wire [1:0] s_axil_bresp;
	output wire s_axil_bvalid;
	input wire s_axil_bready;
	input wire [31:0] s_axil_araddr;
	input wire s_axil_arvalid;
	output wire s_axil_arready;
	output wire [31:0] s_axil_rdata;
	output wire [1:0] s_axil_rresp;
	output wire s_axil_rvalid;
	input wire s_axil_rready;
	assign s_axil_awready = 1'b0;
	assign s_axil_wready = 1'b0;
	assign s_axil_bresp = 2'b00;
	assign s_axil_bvalid = 1'b0;
	assign s_axil_arready = 1'b0;
	assign s_axil_rdata = 32'h00000000;
	assign s_axil_rresp = 2'b00;
	assign s_axil_rvalid = 1'b0;
endmodule
module conv2d_top (
	clk,
	rst,
	s_axil_awaddr,
	s_axil_awvalid,
	s_axil_awready,
	s_axil_wdata,
	s_axil_wstrb,
	s_axil_wvalid,
	s_axil_wready,
	s_axil_bresp,
	s_axil_bvalid,
	s_axil_bready,
	s_axil_araddr,
	s_axil_arvalid,
	s_axil_arready,
	s_axil_rdata,
	s_axil_rresp,
	s_axil_rvalid,
	s_axil_rready,
	done,
	busy
);
	parameter DATA_WIDTH = 8;
	parameter ACC_WIDTH = 32;
	parameter C_IN = 1;
	parameter C_OUT = 1;
	parameter H_IN = 5;
	parameter W_IN = 5;
	parameter K = 3;
	parameter H_OUT = 1;
	parameter W_OUT = 1;
	parameter SHIFT_BITS = 0;
	input wire clk;
	input wire rst;
	input wire [31:0] s_axil_awaddr;
	input wire s_axil_awvalid;
	output reg s_axil_awready;
	input wire [31:0] s_axil_wdata;
	input wire [3:0] s_axil_wstrb;
	input wire s_axil_wvalid;
	output reg s_axil_wready;
	output reg [1:0] s_axil_bresp;
	output reg s_axil_bvalid;
	input wire s_axil_bready;
	input wire [31:0] s_axil_araddr;
	input wire s_axil_arvalid;
	output reg s_axil_arready;
	output reg [31:0] s_axil_rdata;
	output reg [1:0] s_axil_rresp;
	output reg s_axil_rvalid;
	input wire s_axil_rready;
	output reg done;
	output reg busy;
	localparam IDLE = 3'd0;
	localparam LOAD = 3'd1;
	localparam COMPUTE = 3'd2;
	localparam OUTPUT = 3'd3;
	localparam DONE_S = 3'd4;
	reg [2:0] state;
	reg [2:0] next_state;
	reg reg_start;
	reg [31:0] reg_scale_shift;
	reg [4:0] h_cnt;
	reg [4:0] w_cnt;
	reg [2:0] oc_cnt;
	reg compute_valid;
	reg signed [7:0] act_buf [0:24];
	reg signed [7:0] weight_buf [0:8];
	reg signed [31:0] bias_buf [0:0];
	reg signed [7:0] out_buf [0:0];
	wire signed [7:0] mac_a0;
	wire signed [7:0] mac_a1;
	wire signed [7:0] mac_a2;
	wire signed [7:0] mac_a3;
	wire signed [7:0] mac_a4;
	wire signed [7:0] mac_a5;
	wire signed [7:0] mac_a6;
	wire signed [7:0] mac_a7;
	wire signed [7:0] mac_a8;
	wire signed [7:0] mac_b0;
	wire signed [7:0] mac_b1;
	wire signed [7:0] mac_b2;
	wire signed [7:0] mac_b3;
	wire signed [7:0] mac_b4;
	wire signed [7:0] mac_b5;
	wire signed [7:0] mac_b6;
	wire signed [7:0] mac_b7;
	wire signed [7:0] mac_b8;
	wire signed [31:0] mac_out;
	wire mac_en;
	wire signed [31:0] req_in;
	wire signed [7:0] req_out;
	wire req_valid;
	wire compute_done;
	assign compute_done = ((compute_valid && (h_cnt == (H_OUT - 1))) && (w_cnt == (W_OUT - 1))) && (oc_cnt == (C_OUT - 1));
	always @(posedge clk)
		if (rst)
			state <= IDLE;
		else
			state <= next_state;
	always @(*) begin
		next_state = state;
		case (state)
			IDLE:
				if (reg_start)
					next_state = LOAD;
			LOAD: next_state = COMPUTE;
			COMPUTE:
				if (compute_done)
					next_state = OUTPUT;
			OUTPUT: next_state = DONE_S;
			DONE_S:
				if (!reg_start)
					next_state = IDLE;
			default: next_state = IDLE;
		endcase
	end
	always @(posedge clk)
		if ((rst || (state == IDLE)) || (state == LOAD)) begin
			h_cnt <= 5'd0;
			w_cnt <= 5'd0;
			oc_cnt <= 3'd0;
			compute_valid <= 1'b0;
		end
		else if (state == COMPUTE) begin
			compute_valid <= 1'b1;
			if (oc_cnt == (C_OUT - 1)) begin
				oc_cnt <= 3'd0;
				if (w_cnt == (W_OUT - 1)) begin
					w_cnt <= 5'd0;
					if (h_cnt < (H_OUT - 1))
						h_cnt <= h_cnt + 5'd1;
				end
				else
					w_cnt <= w_cnt + 5'd1;
			end
			else
				oc_cnt <= oc_cnt + 3'd1;
		end
	always @(posedge clk)
		if (rst) begin
			done <= 1'b0;
			busy <= 1'b0;
		end
		else begin
			if ((state == OUTPUT) && (next_state == DONE_S))
				done <= 1'b1;
			else if (state == IDLE)
				done <= 1'b0;
			busy <= state == COMPUTE;
		end
	always @(posedge clk)
		if (rst)
			out_buf[0] <= 8'sd0;
		else if (state == DONE_S)
			out_buf[0] <= req_out;
	always @(posedge clk)
		if (rst) begin
			reg_start <= 1'b0;
			reg_scale_shift <= SHIFT_BITS;
			s_axil_awready <= 1'b0;
			s_axil_wready <= 1'b0;
			s_axil_bvalid <= 1'b0;
			s_axil_bresp <= 2'b00;
			s_axil_arready <= 1'b0;
			s_axil_rvalid <= 1'b0;
			s_axil_rdata <= 32'h00000000;
			s_axil_rresp <= 2'b00;
		end
		else begin
			s_axil_awready <= s_axil_awvalid;
			s_axil_wready <= s_axil_wvalid;
			if (s_axil_wvalid && s_axil_wready) begin
				if (s_axil_awaddr == 32'h00000000)
					reg_start <= s_axil_wdata[0];
				else if (s_axil_awaddr == 32'h00000008)
					reg_scale_shift <= s_axil_wdata;
				else if ((s_axil_awaddr >= 32'h00000100) && (s_axil_awaddr < 32'h00000164))
					act_buf[(s_axil_awaddr - 32'h00000100) >> 2] <= s_axil_wdata[7:0];
				else if ((s_axil_awaddr >= 32'h00000200) && (s_axil_awaddr < 32'h00000224))
					weight_buf[(s_axil_awaddr - 32'h00000200) >> 2] <= s_axil_wdata[7:0];
				else if (s_axil_awaddr == 32'h00000300)
					bias_buf[0] <= s_axil_wdata;
				s_axil_bvalid <= 1'b1;
			end
			else if (s_axil_bready)
				s_axil_bvalid <= 1'b0;
			s_axil_arready <= s_axil_arvalid;
			if (s_axil_arvalid && s_axil_arready) begin
				s_axil_rvalid <= 1'b1;
				case (s_axil_araddr)
					32'h00000004: s_axil_rdata <= {30'h00000000, busy, done};
					32'h00000400: s_axil_rdata <= {{24 {out_buf[0][7]}}, out_buf[0]};
					default: s_axil_rdata <= 32'hdeadbeef;
				endcase
			end
			else if (s_axil_rready)
				s_axil_rvalid <= 1'b0;
		end
	wire [4:0] base0;
	wire [4:0] base1;
	wire [4:0] base2;
	assign base0 = (h_cnt * W_IN) + w_cnt;
	assign base1 = ((h_cnt + 5'd1) * W_IN) + w_cnt;
	assign base2 = ((h_cnt + 5'd2) * W_IN) + w_cnt;
	assign mac_a0 = act_buf[base0];
	assign mac_a1 = act_buf[base0 + 5'd1];
	assign mac_a2 = act_buf[base0 + 5'd2];
	assign mac_a3 = act_buf[base1];
	assign mac_a4 = act_buf[base1 + 5'd1];
	assign mac_a5 = act_buf[base1 + 5'd2];
	assign mac_a6 = act_buf[base2];
	assign mac_a7 = act_buf[base2 + 5'd1];
	assign mac_a8 = act_buf[base2 + 5'd2];
	assign mac_b0 = weight_buf[0];
	assign mac_b1 = weight_buf[1];
	assign mac_b2 = weight_buf[2];
	assign mac_b3 = weight_buf[3];
	assign mac_b4 = weight_buf[4];
	assign mac_b5 = weight_buf[5];
	assign mac_b6 = weight_buf[6];
	assign mac_b7 = weight_buf[7];
	assign mac_b8 = weight_buf[8];
	assign mac_en = state == COMPUTE;
	assign req_in = mac_out + bias_buf[0];
	assign req_valid = state == OUTPUT;
	mac_array u_mac(
		.clk(clk),
		.rst(rst),
		.en(mac_en),
		.a0(mac_a0),
		.a1(mac_a1),
		.a2(mac_a2),
		.a3(mac_a3),
		.a4(mac_a4),
		.a5(mac_a5),
		.a6(mac_a6),
		.a7(mac_a7),
		.a8(mac_a8),
		.b0(mac_b0),
		.b1(mac_b1),
		.b2(mac_b2),
		.b3(mac_b3),
		.b4(mac_b4),
		.b5(mac_b5),
		.b6(mac_b6),
		.b7(mac_b7),
		.b8(mac_b8),
		.acc_out(mac_out)
	);
	requantizer u_req(
		.clk(clk),
		.rst(rst),
		.in_data(req_in),
		.shift(reg_scale_shift[4:0]),
		.valid_in(req_valid),
		.out_data(req_out)
	);
endmodule
