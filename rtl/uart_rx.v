// ============================================================================
// uart_rx.v — UART Receiver (8N1)
// 115200 baud @ 100 MHz system clock
// ============================================================================

module uart_rx #(
    parameter CLK_FREQ = 100_000_000,
    parameter BAUD     = 115200
)(
    input  wire       clk,
    input  wire       rst,
    input  wire       rx,          // serial input
    output reg  [7:0] rx_data,     // received byte
    output reg        rx_valid     // pulse high for 1 clock when byte ready
);

    localparam CLKS_PER_BIT = CLK_FREQ / BAUD;        // 868
    localparam HALF_BIT     = CLKS_PER_BIT / 2;       // 434

    localparam S_IDLE  = 0;
    localparam S_START = 1;
    localparam S_DATA  = 2;
    localparam S_STOP  = 3;

    reg [1:0]  state;
    reg [15:0] clk_cnt;
    reg [2:0]  bit_idx;
    reg [7:0]  shift;

    // Double-register rx for metastability
    reg rx_r1, rx_r2;
    always @(posedge clk) begin
        rx_r1 <= rx;
        rx_r2 <= rx_r1;
    end

    always @(posedge clk or posedge rst) begin
        if (rst) begin
            state    <= S_IDLE;
            clk_cnt  <= 0;
            bit_idx  <= 0;
            shift    <= 0;
            rx_data  <= 0;
            rx_valid <= 0;
        end else begin
            rx_valid <= 0;

            case (state)
                S_IDLE: begin
                    clk_cnt <= 0;
                    bit_idx <= 0;
                    if (rx_r2 == 0)           // falling edge = start bit
                        state <= S_START;
                end

                S_START: begin
                    if (clk_cnt < HALF_BIT - 1) begin
                        clk_cnt <= clk_cnt + 1;
                    end else begin
                        clk_cnt <= 0;
                        if (rx_r2 == 0)       // confirm start bit at midpoint
                            state <= S_DATA;
                        else
                            state <= S_IDLE;   // glitch, abort
                    end
                end

                S_DATA: begin
                    if (clk_cnt < CLKS_PER_BIT - 1) begin
                        clk_cnt <= clk_cnt + 1;
                    end else begin
                        clk_cnt <= 0;
                        shift[bit_idx] <= rx_r2;   // LSB first
                        if (bit_idx == 7) begin
                            bit_idx <= 0;
                            state   <= S_STOP;
                        end else begin
                            bit_idx <= bit_idx + 1;
                        end
                    end
                end

                S_STOP: begin
                    if (clk_cnt < CLKS_PER_BIT - 1) begin
                        clk_cnt <= clk_cnt + 1;
                    end else begin
                        clk_cnt  <= 0;
                        rx_data  <= shift;
                        rx_valid <= 1;
                        state    <= S_IDLE;
                    end
                end

                default: state <= S_IDLE;
            endcase
        end
    end

endmodule
