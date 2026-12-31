# TI-SAR ADC + 112 Gb/s PAM4 行為模型（Python）

## 目的

這是一份研究提案用的行為模型：28 nm、ADC-based 112 Gb/s（56 GBd）PAM4 有線接收器中，
一個 GS/s 等級 loop-unrolled 非同步 SAR ADC slice（6-bit，可選 7-bit）的行為模型，
以及把它組成時間交錯（TI）陣列後，slice 誤差如何經過 FFE/DFE 變成 PAM4 BER。

提案目標：每個 slice 1~1.25 GS/s、6-bit、Nyquist SNDR ≥ 31 dB、校正需求低。
論文切入點是「穩健度」與「slice 誤差 → 等化後 PAM4 BER」，不是能效。

> 所有預設參數都是**估計值（assumption）**，來自常見文獻數量級與手算，
> **不是量測值，也不是 PDK 萃取值**。結果只能用來比較趨勢與找出主要誤差來源。

## 檔案

| 檔案 | 內容 |
|---|---|
| `ti_sar_model.py` | 模型本體：SAR slice、TI 陣列、正弦測試、通道脈衝響應、PAM4 鏈路 |
| `sweeps.py` | 所有掃描，輸出 `results.json` 與 `figs/*.png` |
| `tests/test_model.py` | 單元測試（14 項） |
| `results.json` | 本次執行的數值結果（含所有假設參數） |
| `figs/` | 圖 (a)~(e) 與通道脈衝響應、輸出頻譜 |

## 如何執行

只需要 Python 3 + numpy + matplotlib（不需要 scipy）。

```bash
cd research/ti_sar_pam4_model
python3 -m unittest discover -s tests      # 約 2 秒
python3 sweeps.py                           # 完整掃描，4 核心約 60 秒
python3 sweeps.py --quick                   # 快速檢查，約 13 秒
python3 sweeps.py --plot-only               # 只用 results.json 重畫圖
```

所有隨機數都由固定 seed 產生，結果可重現。

## 模型說明

### 1. 單一 SAR slice（`sar_convert`、`SARSlice`）

- N-bit 二進位電容 DAC（MSB 有 2^(N-1) 個單位電容，另加 1 個 dummy）。每個單位電容相對誤差 σu，
  位元權重 = Vfs·C_i/C_total。輸出以**理想**二進位權重重建（沒有數位校正）。
- Loop-unrolled：**每個位元一顆比較器**，各自有獨立的輸入偏移（offset）；每次判斷另加新的比較器雜訊。
- 取樣 kT/C 雜訊：sqrt(2kT/C)（差動）。
- 亞穩態（metastability）：比較器第 k 次判斷時間
  `t_k = t_bit + τ·max(0, ln(v_sat/|v|))`，v 是比較器看到的殘值（含 offset 與雜訊）。
  時間逐位累加；累計時間超過可用轉換時間 `T_avail = conv_frac/fs_slice − t_overhead` 時，
  該位元與其後位元「沒有解出」，用以下方式強制：
  - `meta_mode="zeros"`（預設）：未解位元 = 0（比較器輸出停在 reset 狀態，沒有亞穩態偵測器時的物理行為）。
    在第 k 位逾時，誤差可達 2^(N-1-k) LSB。
  - `meta_mode="midcode"`：逾時那一位設 1、之後設 0，輸出停在正在比較的門檻，誤差 ≈ |殘值|+0.5 LSB
    （代表加一個便宜的亞穩態偵測器）。

### 2. 時間交錯陣列（`TIADC`）

- M 個 slice（預設 64 × 0.875 GS/s = 56 GS/s；也可 48 × 1.167 GS/s）。
- 每個 slice：輸入偏移、增益誤差、取樣時間 skew（零平均），以及上面 slice 內部的所有誤差。
- 共用前端 T/H：一階頻寬 f_th（預設 35 GHz），另加前端雜訊。
- 取樣時鐘隨機 jitter（每個取樣點獨立高斯）。
- 每片晶粒（die）的隨機量由 seed 產生標準常態再乘上 σ，所以同一 seed 掃 σ 時曲線平滑。

### 3. 正弦測試

同調取樣（odd bin，16384 點 TI / 8192 點 slice），無窗 FFT；除 DC 以外，非訊號 bin 全部算 N+D
（含交錯 spur）。輸入 −1 dBFS（在 ADC 輸入端，T/H 衰減已補償）。ENOB = (SNDR−1.76)/6.02。
解析對照：`SNDR_skew = −20·log10(2π·f_in·σ_t)`。

### 4. PAM4 鏈路（`pam4_link`）

1. 56 GBd 均勻隨機 PAM4 符號 {−3,−1,1,3}（i.i.d.，類似 PRBS）。
2. 通道：因果解析模型，DC 增益 1，在 28 GHz 的插入損耗 = 指定值。
   - 60% 損耗來自類集膚效應項 `exp(−α(√(s+ω0)−√ω0))`（f0 = 100 MHz 以下變平，代表 DC 電阻區）；
   - 40% 來自 2 個相同實數極點（類介電／封裝損耗）。
3. 類比 CTLE（1 零點 2 極點，DC 增益 1），預設峰值 = min(0.5×損耗, 12 dB)；再加 T/H 極點。
4. NRZ 脈衝響應在脈衝峰值取樣（假設 CDR 鎖在峰值）。skew 與 jitter 用脈衝響應的一階、二階導數做泰勒展開。
5. AGC：把 |y| 的 1−1e−4 分位數對到 0.95×Vfs/2（少量削波）。
6. TI-ADC（每 UI 一個取樣）。
7. FFE（預設 2 pre + 8 post）+ 1-tap DFE，用前 10 萬個已知符號做最小平方（等同收斂後的資料輔助 LMS/MMSE），
   之後的 90 萬個符號用來評估。DFE 使用真實判決（含錯誤傳播）。
8. 報告：slicer SNR = E[a²]/E[(z−a)²] = 5/MSE；**實際計數**的 SER/BER（Gray 編碼）；
   **Gaussian-tail 估計**：

   `SER = 1.5·Q(√(SNR/5))`、`BER ≈ SER/2 = 0.75·Q(√(SNR/5))`

   （PAM4 間距 2、判斷距離 1、誤差標準差 σ=√MSE；Gray 編碼下一個符號錯誤只錯一個位元）。
   另外也給「genie」計數（DFE 用正確的前一符號），用來區分 DFE 錯誤傳播。

## 預設參數（全部是估計值）

| 參數 | 預設 | 說明 |
|---|---|---|
| 解析度 N | 6 bit | 提案值 |
| 滿刻度 Vfs | 0.6 Vppd | 估計；6-bit LSB = 9.4 mV |
| 單位電容失配 σu | 1 % | 估計（~0.5 fF MOM） |
| 比較器 offset σ（每顆） | 2 mV | 估計：一次粗調後的殘值；未校正的 28 nm StrongARM 約 5~15 mV |
| 比較器雜訊 σ | 1.0 mV rms | 估計 |
| 取樣電容（每邊） | 50 fF | 估計；kT/C ≈ 0.41 mV rms |
| 再生時間常數 τ | 8 ps | 估計 |
| 每位固定延遲 t_bit | 60 ps | 估計：大輸入比較器 + ready 偵測 + DAC 切換/安定 + 邏輯 |
| v_sat | 0.1 V | 估計：輸入大於此值時不需額外再生時間 |
| 可用轉換時間 | 0.6·T_slice − 50 ps | 估計；64 路時 636 ps，48 路時 464 ps |
| slice offset σ | 1 mV | 估計：數位 offset 校正後殘值 |
| slice 增益誤差 σ | 0.5 % | 估計：校正後殘值 |
| skew σ | 100 fs | 估計：skew 校正後殘值 |
| jitter σ | 80 fs rms | 估計 |
| 前端 T/H 頻寬 | 35 GHz（一階） | 估計 |
| 前端雜訊 | 0.6 mV rms | 估計（T/H + buffer + CTLE 雜訊合併） |
| 通道 | 60% 集膚 + 40% 雙極點 | 模型選擇，不是量測通道 |
| CTLE 峰值 | min(0.5·損耗, 12 dB) | 估計 |
| 等化器 | FFE 2+8、DFE 1 tap | 依提案 |

## 主要結果（本次執行，`python3 sweeps.py`，約 60 秒）

### 正弦 SNDR（16 個隨機晶粒，中位數）

| 情況 | SNDR | ENOB |
|---|---|---|
| 單一 slice，6-bit，Nyquist（0.43 GHz） | 35.6 dB（10% 分位 34.3） | 5.6 |
| 64×6b TI，低頻 0.56 GHz | 33.9 dB | 5.3 |
| **64×6b TI，Nyquist 27.4 GHz（標稱）** | **30.6 dB**（範圍 29.9~31.0） | 4.8 |
| 48×6b TI，Nyquist | 30.5 dB | 4.8 |
| 64×7b TI，Nyquist | 31.4 dB | 4.9 |

**在這些假設下，標稱 6-bit 陣列在 Nyquist 差 31 dB 目標約 0.4 dB。**

### (e) 標稱雜訊預算（Nyquist，各項單獨開啟、扣掉量化雜訊）

| 來源 | 佔總雜訊功率 | 單獨時 SNDR |
|---|---|---|
| timing skew（100 fs） | 32.8 % | 35.4 dB |
| 量化（理想 6-bit，−1 dBFS） | 22.2 % | 37.1 dB |
| jitter（80 fs） | 21.9 % | 37.2 dB |
| 比較器 offset（2 mV） | 13.0 % | 39.4 dB |
| 比較器雜訊 | 3.0 % | 45.7 dB |
| slice offset | 2.8 % | 46.1 dB |
| slice 增益 | 2.5 % | 46.6 dB |
| 前端雜訊 / kT/C / DAC 失配 | 1.1 / 0.5 / 0.3 % | ≥ 50 dB |
| 亞穩態 | 本次沒有觀察到逾時 | — |

各項相加 → 30.6 dB；全部同時開啟的模擬 → 30.5 dB（加總假設成立）。
**時序誤差（skew + jitter）佔 55%，是最大來源。**

### (a) 單一 slice 對比較器 offset / 雜訊

- 6-bit：要讓 Nyquist SNDR ≥ 31 dB，每顆比較器 offset σ 約 ≤ 6~7 mV（中位數）或 ≤ 4 mV（10% 最差晶粒），
  即約 0.4~0.7 LSB。比較器雜訊到 4 mV rms 仍 ≥ 31 dB（slice 層級）。
- 7-bit 給約 4 dB 餘裕，但對 offset 更敏感（以 LSB 計）。

### (b) 亞穩態

- 均勻輸入、6-bit：由於其他位元已經用掉平均 81 ps 的額外再生時間，「逾時」在 slack ≲ 12τ 時幾乎每次都發生，
  但大多發生在 LSB，誤差 < 2 LSB。≥ 2 LSB 的錯誤率比逾時率低約 2~5 個數量級。
- 標稱 64×0.875 GS/s：slack = 276 ps = 34τ，模擬到 26τ 已觀察不到逾時；外插約 1e−11~1e−9 / 次轉換。
- 48×1.167 GS/s：slack = 104 ps = 13τ，逾時率約 3~6%（多在 LSB），≥2 LSB 錯誤約 1e−7 量級。30 dB 通道下 48×6b 是唯一在 BER 上看到超出 Gaussian 估計錯誤的變體（但只有 5 個 genie 符號錯誤，統計很弱）。
- 7-bit 在 48 路時（slack 5.5τ）每次轉換都逾時：在 t_bit = 60 ps 的假設下，**48×7-bit 不可行**；
  64×7-bit 的逾時率約 1e−5。
- mid-code 強制只讓 ≥2 LSB 錯誤少約 2~3 倍（因為多數大誤差來自時間在快速判斷時耗盡）。

### (c) TI SNDR vs skew（Nyquist）

- 只有 skew 的模擬與解析式相差 ≤ 0.3 dB（中位數）。
- 只看 skew：σ ≤ 163 fs 可達 31 dB；**加上其他標稱誤差後需要 σ ≤ 84 fs**。

### (d) PAM4（每點 100 萬符號，評估 90 萬；CTLE + FFE 2+8 + DFE 1）

| 損耗 @28 GHz | 理想 ADC SNR | 標稱 ADC SNR | BER（Gaussian 估計） | BER（實際計數） |
|---|---|---|---|---|
| 10 dB | 67.9 dB | 30.1 dB | ~1e−47 | 0 / 1.8e6 位元 |
| 20 dB | 54.2 dB | 26.5 dB | ~1e−21 | 0 / 1.8e6 位元 |
| 30 dB | 28.3 dB | 20.7 dB | 4.9e−7 | 0 / 1.8e6 位元 |
| 35 dB | 23.3 dB | 17.0 dB | 6.0e−4 | 3.3e−3（genie 5.1e−4） |

KP4 FEC 前 BER 門檻 2.4e−4 ↔ slicer SNR ≈ 17.7 dB。

- **ADC 是 25 dB 以上通道的主要限制**：30 dB 時理想 ADC 為 28.3 dB，標稱 ADC 只有 20.7 dB。
- **BER vs ENOB（d1, d2）**：30 dB 通道下，要低於 2.4e−4，Gaussian 估計需要 ENOB（Nyquist 正弦）約 ≥ 4.3，實際計數（含 DFE 錯誤傳播）約 ≥ 4.5；
  6-bit → 5-bit 時 SNR 掉 2.5 dB；7/8-bit 只多 1~1.4 dB（被時序誤差與亞穩態限制）。
- **skew（d3, d4）**：skew 從 50 到 400 fs，正弦 ENOB 從 5.0 掉到 3.5 bit，但 PAM4 slicer SNR 只掉
  0.5 dB（30 dB 通道）到 1.4 dB（10 dB 通道）。原因是 PAM4 在脈衝峰值取樣，主游標斜率 ≈ 0；
  **Nyquist 正弦 ENOB 會高估 skew 對 PAM4 的影響**。這是可以寫進論文的觀點（需要電晶體層驗證）。
- **DFE 錯誤傳播**：30~35 dB 時實際計數 BER 是 Gaussian 估計的 1.4~6 倍；genie 計數（無錯誤傳播）與 Gaussian 估計
  相差 0.25~2.5 倍（只看錯誤數 ≥ 30 的點）。Gaussian 估計不含錯誤傳播，誤差分布也不完全是高斯。
- 等化器敏感度（30 dB）：FFE 4+24 + DFE → 23.2 dB；FFE 2+8 無 DFE → 18.2 dB；無 CTLE → 15.9 dB。

## 限制（沒有模擬的東西）

- 沒有 transistor-level 或 PDK 資料；所有數字是估計。
- 比較器時間模型只有單一 τ 與固定 t_bit；沒有 kickback、記憶效應、PVT、電源雜訊。
- DAC 沒有安定不完全、參考電壓漣波、寄生電容；沒有冗餘（redundancy）位元或數位校正。
- skew、offset、增益都是校正後的固定殘值；沒有模擬校正迴路本身（收斂、追蹤溫度漂移）。
- 前端 T/H 只是一階線性極點：沒有非線性、沒有 track/hold 間的 feedthrough、沒有頻寬失配（每片不同頻寬）。
- jitter 是白色高斯；沒有 TX jitter、SJ、CDR 迴路動態；取樣相位固定在脈衝峰值。
- 通道是解析模型，沒有反射、串音（crosstalk）、實際 S 參數；CTLE 是理想且無雜訊。
- 等化器係數用已知符號一次最小平方，不是實際 LMS 自適應；FFE 對所有 slice 共用。
- 沒有 FEC、沒有 precoding（1+D）；BER 低於 ~1e−6 只能用 Gaussian 估計，而計數與估計可能差數倍。
- 每點只有 1 個 PAM4 晶粒（seed 0）；正弦結果用 16 個晶粒。

## 往電晶體層的下一步建議

1. 把每個估計值換成 28 nm 前模擬值：StrongARM 比較器的 τ、雜訊、offset（Monte Carlo）、t_bit。
2. 在 Spectre 做單一 slice（6-bit loop-unrolled），量 SNDR 與逾時率，回填到本模型做交叉驗證。
3. 時序路徑是最大誤差來源：先決定 skew 校正方式與 jitter 預算（目標 skew ≤ ~85 fs、jitter ≤ ~80 fs），
   並評估 PAM4 下的實際要求（本模型顯示 PAM4 比正弦寬鬆）。
4. 比較器 offset：比較「每顆比較器校正」與「加冗餘位元」對 BER 的影響。
5. 亞穩態：若選 48 路或 7-bit，需要降低 t_bit 或加亞穩態偵測器；用本模型掃 t_bit 找邊界。
6. 換成量測或 IEEE 802.3ck 公開通道的 S 參數，取代解析通道。

---
*所有預設值都是估計值；請在引用前用模擬或量測確認。*
