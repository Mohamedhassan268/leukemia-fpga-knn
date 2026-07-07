

// ============================================================================
// top.v — Leukemia 1-NN Classifier Top Level (4-class; N_FEAT=64, N_PROTO=100)
//         ("1-NN" = 1 nearest neighbour; 64 is the feature count, not K)
//
// Digilent Genesys (Virtex-5 XC5VLX50T)
//
// Protocol:
//   PC → FPGA: 128 bytes (64 features × 2 bytes, big-endian signed int16)
//   FPGA → PC: 1 byte (predicted class 0-3)
//
// LEDs:
//   LD[1:0] = predicted class (00=Benign, 01=Early Pre-B, 10=Pre-B, 11=Pro-B)
//   LD2     = classification done
//   LD7     = receiving data (toggles on each byte)
// ============================================================================

module top #(
    parameter CLK_FREQ = 100_000_000,
    parameter BAUD     = 115200,
    parameter N_PROTO  = 100,
    parameter N_FEAT   = 64
)(
    input  wire       clk,
    input  wire       rst,
    input  wire       uart_rxd,
    output wire       uart_txd,
    output reg  [7:0] led,
    // LCD (HD44780, 4-bit mode)
    output wire       lcd_rs,
    output wire       lcd_rw,
    output wire       lcd_e,
    output wire [3:0] lcd_db
);

    // =========================================================================
    // UART RX
    // =========================================================================
    wire [7:0] rx_data;
    wire       rx_valid;

    uart_rx #(.CLK_FREQ(CLK_FREQ), .BAUD(BAUD)) u_rx (
        .clk(clk), .rst(rst),
        .rx(uart_rxd),
        .rx_data(rx_data),
        .rx_valid(rx_valid)
    );

    // =========================================================================
    // UART TX
    // =========================================================================
    reg  [7:0] tx_data;
    reg        tx_start;
    wire       tx_busy;

    uart_tx #(.CLK_FREQ(CLK_FREQ), .BAUD(BAUD)) u_tx (
        .clk(clk), .rst(rst),
        .tx_data(tx_data),
        .tx_start(tx_start),
        .tx(uart_txd),
        .tx_busy(tx_busy)
    );

    // =========================================================================
    // KNN classifier
    // =========================================================================
    reg         feat_wr_en;
    reg  [5:0]  feat_wr_addr;
    reg  signed [15:0] feat_wr_data;
    reg         knn_start;
    wire        knn_done;
    wire [1:0]  knn_class;

    knn_classifier #(
        .N_PROTO(N_PROTO),
        .N_FEAT(N_FEAT)
    ) u_knn (
        .clk(clk), .rst(rst),
        .feat_wr_en(feat_wr_en),
        .feat_wr_addr(feat_wr_addr),
        .feat_wr_data(feat_wr_data),
        .start(knn_start),
        .done(knn_done),
        .pred_class(knn_class)
    );

    // =========================================================================
    // LCD controller
    // =========================================================================
    wire lcd_update = (state == S_WAIT && !tx_busy && !tx_start);

    lcd_ctrl #(.CLK_FREQ(CLK_FREQ)) u_lcd (
        .clk      (clk),
        .rst      (rst),
        .update   (lcd_update),
        .class_in (result_class),
        .lcd_rs   (lcd_rs),
        .lcd_rw   (lcd_rw),
        .lcd_e    (lcd_e),
        .lcd_db   (lcd_db)
    );

    // =========================================================================
    // Control FSM
    // =========================================================================
    localparam TOTAL_BYTES = N_FEAT * 2;   // 128

    localparam S_RECEIVE  = 2'd0;
    localparam S_CLASSIFY = 2'd1;
    localparam S_RESPOND  = 2'd2;
    localparam S_WAIT     = 2'd3;

    reg [1:0]  state;
    reg [7:0]  byte_cnt;           // 0..127
    reg [7:0]  high_byte;
    reg [1:0]  result_class;

    always @(posedge clk or posedge rst) begin
        if (rst) begin
            state        <= S_RECEIVE;
            byte_cnt     <= 0;
            high_byte    <= 0;
            feat_wr_en   <= 0;
            feat_wr_addr <= 0;
            feat_wr_data <= 0;
            knn_start    <= 0;
            tx_start     <= 0;
            tx_data      <= 0;
            result_class <= 0;
            led          <= 8'b0;
        end else begin
            feat_wr_en <= 0;
            knn_start  <= 0;
            tx_start   <= 0;

            case (state)
                // ---------------------------------------------------------
                // Receive 128 bytes → 64 features (big-endian int16)
                // ---------------------------------------------------------
                S_RECEIVE: begin
                    led[7] <= byte_cnt[0];

                    if (rx_valid) begin
                        if (byte_cnt[0] == 0) begin
                            high_byte <= rx_data;
                        end else begin
                            feat_wr_en   <= 1;
                            feat_wr_addr <= byte_cnt[7:1];
                            feat_wr_data <= {high_byte, rx_data};
                        end

                        if (byte_cnt == TOTAL_BYTES - 1) begin
                            byte_cnt <= 0;
                            state    <= S_CLASSIFY;
                        end else begin
                            byte_cnt <= byte_cnt + 1;
                        end
                    end
                end

                // ---------------------------------------------------------
                // Run KNN-1 classification
                // ---------------------------------------------------------
                S_CLASSIFY: begin
                    led[7:3] <= 5'b00100;

                    if (!knn_done && !knn_start) begin
                        knn_start <= 1;
                    end

                    if (knn_done) begin
                        result_class <= knn_class;
                        state        <= S_RESPOND;
                    end
                end

                // ---------------------------------------------------------
                // Send result byte
                // ---------------------------------------------------------
                S_RESPOND: begin
                    if (!tx_busy) begin
                        tx_data  <= {6'b0, result_class};
                        tx_start <= 1;
                        state    <= S_WAIT;
                    end
                end

                // ---------------------------------------------------------
                // Wait for TX, update LEDs, return to receive
                // ---------------------------------------------------------
                S_WAIT: begin
                    if (!tx_busy && !tx_start) begin
                        led[1:0] <= result_class;
                        led[2]   <= 1;
                        led[7:3] <= 5'b0;
                        state    <= S_RECEIVE;
                    end
                end

                default: state <= S_RECEIVE;
            endcase
        end
    end

endmodule
