# 智装有约 · 家装数据挖掘平台

**挑战任务：** 家装场景下的住宅案例聚类与双向推荐  
**组员：** 乔瑞浩、黄晨航、陆子涵、武昊骞

[项目仓库](https://github.com/qiaoruihao-coder/data-mining-platform) · [本次提交版本 `2f54c74`](https://github.com/qiaoruihao-coder/data-mining-platform/tree/2f54c746aef77898f657ed93cf30a9c31769fcb8)

平台用加权 K-means 对住宅案例进行聚类，分别处理风格、户型等类别特征和面积、单位造价等数值特征。业主可以根据面积、预算和装修需求查找相似案例；服务方可以根据历史订单和专长筛选需求。没有历史订单时，平台按城市和专长推荐。

## 本地运行

需要 Git、Node.js 20.19 或更高版本和 npm，建议使用 Node.js 22。以下命令适用于 Windows PowerShell，请在全新目录中运行，使用独立开发数据库。

```powershell
git clone https://github.com/qiaoruihao-coder/data-mining-platform.git
cd data-mining-platform
git checkout 2f54c746aef77898f657ed93cf30a9c31769fcb8
cd ai-home-platform
npm.cmd ci
Copy-Item .env.example .env
npm.cmd run db:setup
npm.cmd run dev
```

启动后访问 <http://localhost:3000>。项目仓库不包含线上业务数据库，本地初始化后的记录与线上演示记录可能不同。
