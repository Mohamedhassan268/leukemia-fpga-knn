// ============================================================================
// uart_tx.v — UART Transmitter (8N1)
// 115200 baud @ 100 MHz system clock
// ============================================================================

module uart_tx #(
    parameter CLK_FREQ = 100_000_000,
    parameter BAUD     = 115200
)(
    input  wire       clk,
    input  wire       rst,
    input  wire [7:0] tx_data,     // byte to send
    input  wire       tx_start,    // pulse to begin transmission
    output reg        tx,          // serial output
    output reg        tx_busy      // high while transmitting
);

    localparam CLKS_PER_BIT = CLK_FREQ / BAUD;  // 868

    localparam S_IDLE  = 0;
    localparam S_START = 1;
    localparam S_DATA  = 2;
    localparam S_STOP  = 3;

    reg [1:0]  state;
    reg [15:0] clk_cnt;
    reg [2:0]  bit_idx;
    reg [7:0]  shift;

    always @(posedge clk or posedge rst) begin
        if (rst) begin
            state   <= S_IDLE;
            clk_cnt <= 0;
            bit_idx <= 0;
            shift   <= 0;
            tx      <= 1;          // idle high
            tx_busy <= 0;
        end else begin
            case (state)
                S_IDLE: begin
                    tx      <= 1;
                    tx_busy <= 0;
                    clk_cnt <= 0;
                    bit_idx <= 0;
                    if (tx_start) begin
                        shift   <= tx_data;
                        tx_busy <= 1;
                        state   <= S_START;
                    end
                end

                S_START: begin
                    tx <= 0;       // start bit
                    if (clk_cnt < CLKS_PER_BIT - 1) begin
                        clk_cnt <= clk_cnt + 1;
                    end else begin
                        clk_cnt <= 0;
                        state   <= S_DATA;
                    end
                end

                S_DATA: begin
                    tx <= shift[bit_idx];  // LSB first
                    if (clk_cnt < CLKS_PER_BIT - 1) begin
                        clk_cnt <= clk_cnt + 1;
                    end else begin
                        clk_cnt <= 0;
                        if (bit_idx == 7) begin
                            bit_idx <= 0;
                            state   <= S_STOP;
                        end else begin
                            bit_idx <= bit_idx + 1;
                        end
                    end
                end

                S_STOP: begin
                    tx <= 1;       // stop bit
                    if (clk_cnt < CLKS_PER_BIT - 1) begin
                        clk_cnt <= clk_cnt + 1;
                    end else begin
                        clk_cnt <= 0;
                        state   <= S_IDLE;
                    end
                end

                default: state <= S_IDLE;
            endcase
        end
    end

endmodule
