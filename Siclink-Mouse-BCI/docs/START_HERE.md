# SiClink Mouse Visual Reconstruction BCI Competition

> **Quick Start (4 Steps)**
> 1. **Download the release:** On **Data**, choose **Download All → Download as zip** (~288 MB). After extraction, open `siclink_competition_files/`. Alternatively, download that folder directly from **Data Explorer**; its ZIP opens directly to the same four directories.
> 2. **Open the guide:** Keep the four directories together. Open `participant_package_en/README.md` or `participant_package_zh/README.md` after extraction, or expand the corresponding folder in Data Explorer. Run the commands in your chosen starter directory.
> 3. **Choose one workflow:** A: predict all four tasks. B: reuse Tasks 1–3 from a prior Kaggle submission and replace or add the 600 Task 4 predictions. **Match by `sample_id`, not position:** Task 4 loads `mice2` first, while the template starts with `mice1`. Demo IDs are local to the demo.
> 4. **Check and submit:** Run the guide’s `--check` command. Under **Submit Prediction → File Upload**, upload the ZIP containing one 30,800-row `submission.csv`: `kaggle_submission.zip` (A) or `kaggle_submission_merged.zip` (B). Do not upload the intermediate PNG archive or demo outputs.

## 四步开始

1. 在 **Data** 页选择 **Download All → Download as zip**（约 288 MB），解压后进入 `siclink_competition_files/`。也可以在 **Data Explorer** 中选中该文件夹，点击文件夹名称旁的下载图标，解压后直接可见相同的四个目录。
2. 保持四个目录并列，解压后打开 `participant_package_zh/README.md`（中文）或 `participant_package_en/README.md`（英文），也可在 Data Explorer 中逐级展开查看。在所选语言包目录运行命令。
3. **两种方式任选其一：** A 生成四项完整预测；B 从旧提交复用前三项，新增或替换任务四的 600 张预测。**按 `sample_id` 匹配，不按位置填表**：任务四先加载 `mice2`，模板却从 `mice1` 开始。演示集 ID 仅在演示集内有效。
4. 执行所选方式的 `--check` 命令后，在 **Submit Prediction → File Upload** 上传仅含一份 30,800 行预测的 `submission.csv` 的压缩包：A 为 `kaggle_submission.zip`，B 为 `kaggle_submission_merged.zip`。请勿上传中间 PNG 包或演示结果。
