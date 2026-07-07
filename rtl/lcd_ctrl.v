// lcd_ctrl.v — HD44780-compatible 16x2 LCD controller (4-bit bus, 100 MHz)
//
// Line 1 (static):  "ALL Classifier  "
// Line 2 (dynamic): class name, updated on each `update` pulse
//
// 4-bit interface: only DB[7:4] used. RW tied low (write-only).
// Timing base: 10 µs tick — generous vs HD44780 minimums (1 µs cycle).

module lcd_ctrl #(
    parameter CLK_FREQ = 100_000_000
)(
    input  wire       clk,
    input  wire       rst,
    input  wire       update,       // 1-cycle pulse: new result ready
    input  wire [1:0] class_in,     // 0=Benign 1=E.Pre-B 2=Pre-B 3=Pro-B
    output reg        lcd_rs,       // 0=command, 1=data
    output wire       lcd_rw,       // always 0 (write-only)
    output reg        lcd_e,        // enable (falling edge latches)
    output reg  [3:0] lcd_db        // DB[7:4] (4-bit mode)
);

assign lcd_rw = 1'b0;

// ── 10 µs prescaler ───────────────────────────────────────────────────────
localparam integer TICK_MAX = CLK_FREQ / 100_000;
reg [$clog2(TICK_MAX)-1:0] pcnt;
wire tick = (pcnt == TICK_MAX - 1);
always @(posedge clk or posedge rst)
    pcnt <= (rst || tick) ? 0 : pcnt + 1;

// ── Nibble sender ─────────────────────────────────────────────────────────
// Send RS + DB[7:4] with compliant E pulse (3 ticks = 30 µs per nibble).
// nib_go: 1-cycle trigger from FSM.
// nib_done: 1-cycle pulse when finished (used by FSM to advance).

reg [1:0] nst;
reg       nib_go;
reg [3:0] nib_d;
reg       nib_rs_in;

wire nib_busy = (nst != 0);
wire nib_done = (nst == 2'd2 && tick);

always @(posedge clk or posedge rst) begin
    if (rst) begin
        nst <= 0; lcd_rs <= 0; lcd_e <= 0; lcd_db <= 0;
    end else begin
        if (nib_go && !nib_busy) begin
            lcd_rs <= nib_rs_in;
            lcd_db <= nib_d;
            lcd_e  <= 0;
            nst    <= 2'd1;
        end else if (tick) begin
            case (nst)
                2'd1: begin lcd_e <= 1; nst <= 2'd2; end
                2'd2: begin lcd_e <= 0; nst <= 2'd0; end
                default: ;
            endcase
        end
    end
end

// ── Class name lookup (line 2, 16 chars, space-padded) ────────────────────
// char_idx drives this combinatorially; FSM updates char_idx.
reg [3:0] char_idx;
reg [7:0] cur_char;
always @(*) begin
    cur_char = " ";
    case ({class_in, char_idx})
        {2'd0,4'd0}: cur_char="B"; {2'd0,4'd1}: cur_char="e";
        {2'd0,4'd2}: cur_char="n"; {2'd0,4'd3}: cur_char="i";
        {2'd0,4'd4}: cur_char="g"; {2'd0,4'd5}: cur_char="n";
        {2'd1,4'd0}: cur_char="E"; {2'd1,4'd1}: cur_char=".";
        {2'd1,4'd2}: cur_char="P"; {2'd1,4'd3}: cur_char="r";
        {2'd1,4'd4}: cur_char="e"; {2'd1,4'd5}: cur_char="-";
        {2'd1,4'd6}: cur_char="B";
        {2'd2,4'd0}: cur_char="P"; {2'd2,4'd1}: cur_char="r";
        {2'd2,4'd2}: cur_char="e"; {2'd2,4'd3}: cur_char="-";
        {2'd2,4'd4}: cur_char="B";
        {2'd3,4'd0}: cur_char="P"; {2'd3,4'd1}: cur_char="r";
        {2'd3,4'd2}: cur_char="o"; {2'd3,4'd3}: cur_char="-";
        {2'd3,4'd4}: cur_char="B";
        default: cur_char = " ";
    endcase
end

// ── Init ROM (combinatorial) ───────────────────────────────────────────────
// Provides {nib_only, rs, byte, delay_ticks} for each init step.
// Steps 0-3:  8→4-bit preamble (nibble-only sends, RS=0).
// Steps 4-7:  config commands.
// Steps 8-24: cursor line1 + "ALL Classifier  " (16 chars).
// Steps 25-41: cursor line2 + 16 spaces.
// Step  42:   sentinel → go to IDLE.

reg [5:0]  rom_idx;
reg        r_nib_only, r_rs;
reg [7:0]  r_byte;
reg [10:0] r_dly;

always @(*) begin
    r_nib_only=0; r_rs=0; r_byte=8'h00; r_dly=11'd5;
    case (rom_idx)
        6'd0:  begin r_nib_only=1; r_byte=8'h30; r_dly=11'd500;  end
        6'd1:  begin r_nib_only=1; r_byte=8'h30; r_dly=11'd20;   end
        6'd2:  begin r_nib_only=1; r_byte=8'h30; r_dly=11'd20;   end
        6'd3:  begin r_nib_only=1; r_byte=8'h20; r_dly=11'd5;    end
        6'd4:  begin r_byte=8'h28; r_dly=11'd5;   end
        6'd5:  begin r_byte=8'h0C; r_dly=11'd5;   end
        6'd6:  begin r_byte=8'h01; r_dly=11'd200; end
        6'd7:  begin r_byte=8'h06; r_dly=11'd5;   end
        6'd8:  begin r_byte=8'h80; r_dly=11'd5;   end
        6'd9:  begin r_rs=1; r_byte="A"; r_dly=11'd5; end
        6'd10: begin r_rs=1; r_byte="L"; r_dly=11'd5; end
        6'd11: begin r_rs=1; r_byte="L"; r_dly=11'd5; end
        6'd12: begin r_rs=1; r_byte=" "; r_dly=11'd5; end
        6'd13: begin r_rs=1; r_byte="C"; r_dly=11'd5; end
        6'd14: begin r_rs=1; r_byte="l"; r_dly=11'd5; end
        6'd15: begin r_rs=1; r_byte="a"; r_dly=11'd5; end
        6'd16: begin r_rs=1; r_byte="s"; r_dly=11'd5; end
        6'd17: begin r_rs=1; r_byte="s"; r_dly=11'd5; end
        6'd18: begin r_rs=1; r_byte="i"; r_dly=11'd5; end
        6'd19: begin r_rs=1; r_byte="f"; r_dly=11'd5; end
        6'd20: begin r_rs=1; r_byte="i"; r_dly=11'd5; end
        6'd21: begin r_rs=1; r_byte="e"; r_dly=11'd5; end
        6'd22: begin r_rs=1; r_byte="r"; r_dly=11'd5; end
        6'd23: begin r_rs=1; r_byte=" "; r_dly=11'd5; end
        6'd24: begin r_rs=1; r_byte=" "; r_dly=11'd5; end
        6'd25: begin r_byte=8'hC0; r_dly=11'd5;   end
        // 6'd26..6'd41: spaces (default r_rs=0,r_byte=0 won't write correctly,
        // so explicitly set rs=1 and byte=' ')
        6'd26,6'd27,6'd28,6'd29,6'd30,6'd31,6'd32,6'd33,
        6'd34,6'd35,6'd36,6'd37,6'd38,6'd39,6'd40,6'd41:
            begin r_rs=1; r_byte=" "; r_dly=11'd5; end
        default: begin end
    endcase
end

localparam ROM_END = 6'd42;

// ── Update-sequence byte/rs mux ───────────────────────────────────────────
// upd_idx=0: cursor cmd 0xC0; upd_idx=1..16: character data.
reg [4:0]  upd_idx;
reg [7:0]  upd_byte;
reg        upd_rs;
always @(*) begin
    if (upd_idx == 0) begin
        upd_byte = 8'hC0;
        upd_rs   = 1'b0;
    end else begin
        upd_byte = cur_char;
        upd_rs   = 1'b1;
    end
end

// ── Main FSM ──────────────────────────────────────────────────────────────
localparam [2:0]
    S_PWRON = 3'd0,
    S_SEQ   = 3'd1,
    S_IDLE  = 3'd2,
    S_UPD   = 3'd3;

reg [2:0]  state;
reg [2:0]  ph;
reg [10:0] dcnt;
reg [1:0]  class_lat;

wire dly_done = (dcnt == 0);

always @(posedge clk or posedge rst) begin
    if (rst) begin
        state     <= S_PWRON;
        rom_idx   <= 0;
        upd_idx   <= 0;
        ph        <= 0;
        char_idx  <= 0;
        class_lat <= 0;
        nib_go    <= 0;
        nib_d     <= 0;
        nib_rs_in <= 0;
        dcnt      <= 11'd1500;   // 15 ms power-on wait
    end else begin
        nib_go <= 0;

        // Tick-driven delay decrement (single driver here, not elsewhere)
        if (tick && !dly_done) dcnt <= dcnt - 1;

        case (state)

            // ── Wait 15 ms before touching the LCD ───────────────────
            S_PWRON: begin
                if (tick && dly_done) begin
                    dcnt  <= 0;
                    state <= S_SEQ;
                    ph    <= 0;
                end
            end

            // ── Init ROM sequencer ────────────────────────────────────
            S_SEQ: begin
                if (rom_idx == ROM_END) begin
                    state <= S_IDLE;
                end else begin
                    case (ph)
                        3'd0: begin   // trigger high nibble
                            nib_rs_in <= r_rs;
                            nib_d     <= r_byte[7:4];
                            nib_go    <= 1;
                            ph        <= 3'd1;
                        end
                        3'd1: begin   // wait high nibble done
                            if (nib_done) begin
                                if (r_nib_only) begin
                                    dcnt <= r_dly; ph <= 3'd4;
                                end else begin
                                    ph <= 3'd2;
                                end
                            end
                        end
                        3'd2: begin   // trigger low nibble
                            nib_rs_in <= r_rs;
                            nib_d     <= r_byte[3:0];
                            nib_go    <= 1;
                            ph        <= 3'd3;
                        end
                        3'd3: begin   // wait low nibble done
                            if (nib_done) begin
                                dcnt <= r_dly; ph <= 3'd4;
                            end
                        end
                        3'd4: begin   // post-delay
                            if (tick && dly_done) begin
                                rom_idx <= rom_idx + 1;
                                ph      <= 3'd0;
                            end
                        end
                        default: ph <= 3'd0;
                    endcase
                end
            end

            // ── Idle: wait for classification result ──────────────────
            S_IDLE: begin
                if (update) begin
                    class_lat <= class_in;
                    upd_idx   <= 0;
                    char_idx  <= 0;
                    ph        <= 3'd0;
                    state     <= S_UPD;
                end
            end

            // ── Write line 2 with class name ──────────────────────────
            // upd_idx=0 → cursor cmd; upd_idx=1..16 → class chars.
            S_UPD: begin
                // Update char_idx so combinatorial lookup is correct
                // for the *next* upd_idx (precompute 1 cycle ahead).
                case (ph)
                    3'd0: begin
                        nib_rs_in <= upd_rs;
                        nib_d     <= upd_byte[7:4];
                        nib_go    <= 1;
                        ph        <= 3'd1;
                    end
                    3'd1: begin
                        if (nib_done) ph <= 3'd2;
                    end
                    3'd2: begin
                        nib_rs_in <= upd_rs;
                        nib_d     <= upd_byte[3:0];
                        nib_go    <= 1;
                        ph        <= 3'd3;
                    end
                    3'd3: begin
                        if (nib_done) begin
                            dcnt <= 11'd5;
                            ph   <= 3'd4;
                        end
                    end
                    3'd4: begin
                        if (tick && dly_done) begin
                            if (upd_idx == 5'd16) begin
                                state <= S_IDLE;
                            end else begin
                                upd_idx  <= upd_idx + 1;
                                // char_idx = new upd_idx - 1 (next char to display)
                                char_idx <= upd_idx[3:0]; // upd_idx before increment = future upd_idx-1
                                ph       <= 3'd0;
                            end
                        end
                    end
                    default: ph <= 3'd0;
                endcase
            end

            default: state <= S_PWRON;
        endcase
    end
end

endmodule
