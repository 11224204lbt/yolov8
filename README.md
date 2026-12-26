# 人工智慧期末報告  11224204林柏廷,11224210賴宣妤


## 題目:使用YOLOv8實現面部表情識別

### 專題簡介 (Project Introduction)

本專題實作一套臉部表情物件偵測系統。蒐集 angry、fear、happy 三種表情的影像，使用 Roboflow 標註人臉位置與表情類別，並在 Google Colab 上以 Ultralytics YOLOv8 進行訓練與評估。

### 開發環境與技術架構 (Development Environment)


訓練平台：Google Colab


程式語言：Python


深度學習套件：Ultralytics YOLOv8（PyTorch）


基礎模型：YOLOv8x（yolov8x.pt）


標註工具：Roboflow


資料儲存：Google 雲端硬碟


### 完整實作步驟說明 (Step-by-Step Implementation)

#### 第一階段：資料集準備與標註

##### 步驟 1：蒐集表情影像

![03](https://github.com/11224204lbt/yolov8/blob/0695fc78f995cce7f950387d5f77d03b04fdb4da/1.png)

圖 1：蒐集的 angry、fear、happy 表情影像

##### 步驟 2：使用 Roboflow 標註

![03](https://github.com/11224204lbt/yolov8/blob/0695fc78f995cce7f950387d5f77d03b04fdb4da/2.png)

圖 2：Roboflow 標註畫面，框選人臉並標記表情類別

##### 步驟 3：上傳資料集到雲端硬碟

![03](https://github.com/11224204lbt/yolov8/blob/0695fc78f995cce7f950387d5f77d03b04fdb4da/4.png)

圖 3：將 yolov8.zip 上傳至 Google 雲端硬碟

#### 第二階段：Google Colab 環境建置

##### 步驟 4：掛載雲端硬碟

![03](https://github.com/11224204lbt/yolov8/blob/0695fc78f995cce7f950387d5f77d03b04fdb4da/3.png)

圖 4：允許筆記本存取 Google 雲端硬碟

##### 步驟 5：安裝套件、解壓縮資料集

安裝 ultralytics，掛載雲端硬碟後解壓縮資料集。

#### 第三階段：模型訓練

##### 步驟 6：執行訓練


訓練指令

```bash
!pip install ultralytics
!unzip -q "/content/drive/MyDrive/ace-emotion-detection-YOLO-v8/yolov8.zip" -d /content/dataset
```

### 訓練批次預覽

![訓練批次 1](https://github.com/11224204lbt/yolov8/blob/14e26cc4376ae17ef0c3e61aba8e1cc183aa7ad3/train_batch.jpg)
![訓練批次 2](https://github.com/11224204lbt/yolov8/blob/14e26cc4376ae17ef0c3e61aba8e1cc183aa7ad3/train_batch1.jpg)

圖 5：訓練時的影像與標註框（0 = angry、1 = fear、2 = happy）


![03](https://github.com/11224204lbt/yolov8/blob/0695fc78f995cce7f950387d5f77d03b04fdb4da/5.png)

圖 6：在 Colab 執行訓練

![03](https://github.com/11224204lbt/yolov8/blob/0695fc78f995cce7f950387d5f77d03b04fdb4da/8.png)

圖 7：完成 100 個 epoch 的訓練

#### 第四階段：訓練結果

| 類別 | 驗證張數 | mAP@0.5 |
|---|---|---|
| angry | 2 | 0.143 |
| fear | 2 | 0.548 |
| happy | 2 | 0.545 |
| 全部 | 6 | 0.412 |

整體 mAP@0.5:0.95 為 0.15，Recall 為 1，但 Precision 僅約 0.004，代表誤偵測非常多。

訓練環境：Tesla T4、Python 3.13、Ultralytics 8.4.254

![03](https://github.com/11224204lbt/yolov8/blob/0695fc78f995cce7f950387d5f77d03b04fdb4da/6.png)

圖 8：訓練與驗證的 loss 曲線

![03](https://github.com/11224204lbt/yolov8/blob/0695fc78f995cce7f950387d5f77d03b04fdb4da/7.png)

圖 9：正規化混淆矩陣

![03](https://github.com/11224204lbt/yolov8/blob/c16e98f7972bee2271a36f0b97291ab4d21cd9d1/BoxPR_curve.svg)

圖 10：Precision-Recall 曲線（mAP@0.5 約 41%）

### 遭遇問題與檢討 (Troubleshooting & Challenges)

#### 1. 資料量不足

- 問題描述：驗證集只有 6 張（每類 2 張），Precision 很低，評估數據也不穩定。
- 改進方向：增加各類別影像數量，改用 YOLOv8n 或 YOLOv8s 重新訓練比較。

#### 2. 重複解壓縮時出現覆蓋提示

- 問題描述：再次執行 `unzip` 時，會詢問是否覆蓋既有檔案。
- 解決方式：輸入 `A` 全部覆蓋，或在指令加上 `-o`。

### 參考資料

- [实战 | 使用YOLOv8实现面部表情识别（知乎）](https://zhuanlan.zhihu.com/p/1927118824295102227)
- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)

完整程式見 `Expression.ipynb`
