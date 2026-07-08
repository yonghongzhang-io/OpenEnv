# arXiv 投稿指引 / arXiv Submission Guide — ComtradeBench

**目标 / Goal**: 把 ComtradeBench paper 发到 arXiv，拿一个可引用的 `arxiv.org/abs/XXXX` link + 获奖背书。
**预计时间 / Time**: 首次约 1-2 天（含 endorsement 等待），熟练后 15 分钟。

---

## 📋 arXiv 投稿前提条件 / Prerequisites

### 1. arXiv 账号 / Account
- 注册 https://arxiv.org/user/register
- 用**学术邮箱**注册更容易（.edu / 大学邮箱）/ Use academic email if possible
- 你的队友里 Xieyong (NWPU)、Shadi (UAM)、Phong (IMDEA) 都有学术邮箱 → **让他们其中一位注册或做 co-author** 可加速 / Use a teammate's academic email

### 2. Endorsement（背书）⚠️ 新人最大障碍 / Biggest hurdle for newcomers
arXiv 的 **cs.LG / cs.CL / cs.AI** 分类要求 endorsement（防垃圾论文）/ requires endorsement.

**三种获得方式 / Three ways to get it**:
- **A. 学术邮箱自动豁免** / Academic email auto-exempt: 用 .edu / 大学邮箱注册，很多情况下自动获得 endorsement 资格 / often auto-exempts
- **B. 找已发过 arXiv 的人背书** / Ask someone who's published: 你认识的导师、同学、同事，他们一键背书 / one-click endorse
- **C. arXiv endorsement 系统** / arXiv system: 投稿时系统会给你一个 endorsement code，你转发给合格的人 / system gives a code to forward

**最快路径**: 让 Xieyong/Shadi/Phong 用学术邮箱注册做 submitting author / Have a teammate with academic email submit.

---

## 📄 投稿材料 / Submission materials

arXiv 接受两种格式 / Two formats accepted:

### 格式 1: PDF 直接上传（最简单）/ PDF upload (simplest)
- 直接上传 `comtradebench_paper.pdf`
- ⚠️ arXiv 偏好 LaTeX 源码，纯 PDF 会被标记 "no source" / arXiv prefers LaTeX source
- **可以用，但不是最专业** / Works but not ideal

### 格式 2: LaTeX 源码（专业，推荐最终用）/ LaTeX source (recommended eventually)
- 需要把 markdown 转成 LaTeX / Convert markdown to LaTeX
- 用 arXiv 友好的模板（见下）/ Use arXiv-friendly template

---

## 🎯 推荐的两步走策略 / Recommended two-step strategy

### 步骤 1（现在，快速）: 用 PDF 占位发 arXiv / Quick PDF submission now
1. 用现有的 `comtradebench_paper.pdf`
2. 拿到 arXiv ID + 获奖背书 link
3. 立刻可以在简历/LinkedIn/Twitter 用

### 步骤 2（投会议前）: 转 LaTeX 专业版 / Convert to LaTeX before conference
1. 用 NeurIPS / arXiv LaTeX 模板重排
2. 替换 arXiv 上的版本（arXiv 支持 v2, v3 版本更新）/ arXiv supports versioning

---

## 📝 arXiv 投稿表单填写 / arXiv submission form

### 分类 / Categories (选 2-3 个)
- **主分类 / Primary**: `cs.LG` (Machine Learning) 或 `cs.CL` (Computation and Language)
- **次分类 / Secondary**: `cs.AI` (Artificial Intelligence), `cs.SE` (Software Engineering, 因为有 API reliability)

### 标题 / Title
```
ComtradeBench: An OpenEnv Benchmark for Reliable LLM Tool-Use Under Adversarial API Conditions
```

### 作者 / Authors
```
Yonghong Zhang, Xieyong Wang, Shadi Motaali, Ruiqi Hu, Phong Vu
```
⚠️ **先跟队员确认作者顺序 + 是否都同意署名** / Confirm author order + consent with team first.

### Abstract
复制 paper 的 abstract（约 250 字）/ Copy the abstract from the paper.

### Comments 字段（可选但建议填）/ Comments field
```
2nd place, AgentX-AgentBeats OpenEnv Custom Track (Meta x Hugging Face x Berkeley RDI), 2026. Code, live Docker environment, and all evaluation artifacts available at https://github.com/yonghongzhang-io/comtrade-openenv
```

---

## ⚠️ 投稿前必须确认 / Must-confirm before submitting

### 1. 作者署名权 / Authorship consent
- [ ] 所有 co-author 同意署名 + 同意作者顺序 / All co-authors consent
- [ ] 作者机构信息准确（我用了 NWPU/UAM/IMDEA，**请核对！**）/ Verify affiliations
- [ ] 通讯作者确定 / Corresponding author decided

### 2. 内容准备 / Content readiness
- [ ] References 改成真实引用（现在部分是 placeholder）/ Real citations
- [ ] 图片在 PDF 里正常显示 / Figures render in PDF
- [ ] 没有未脱敏的 API key / 隐私信息 / No leaked secrets

### 3. License 选择 / License
- arXiv 推荐 **CC BY 4.0**（最开放，利于引用）/ CC BY 4.0 recommended
- 或 **arXiv non-exclusive license**（保守）/ or arXiv default

---

## 🚀 投稿步骤 / Step-by-step

1. 登录 https://arxiv.org
2. 点 "Submit" → "Start New Submission"
3. 选分类: `cs.LG` (primary) + `cs.AI`, `cs.CL` (secondary)
4. 上传文件:
   - PDF 路径: `/Users/yonghong/Desktop/AIAgentCompetition/phase2/OpenEnv/envs/comtrade_env/paper/comtradebench_paper.pdf`
5. 填 metadata（title, authors, abstract, comments）
6. 选 license (CC BY 4.0)
7. Preview → 检查渲染 / check rendering
8. Submit
9. 等待 arXiv moderation（通常 1 个工作日）/ Wait ~1 business day for moderation
10. 上线后拿到 `arxiv.org/abs/26XX.XXXXX`

---

## 📅 投稿时机 / Timing

arXiv 每天 UTC 20:00 (美东 16:00) 截止当日处理 / Daily cutoff.
- 工作日提交 → 第二个工作日上线 / weekday submit → next business day live
- 周末提交 → 周一处理 / weekend submit → Monday

**建议周二至周四提交**，避开周末延迟 / Submit Tue-Thu.

---

## 💡 发完 arXiv 后做什么 / After arXiv goes live

1. **更新 GitHub README** 加 arXiv badge:
   ```markdown
   [![arXiv](https://img.shields.io/badge/arXiv-26XX.XXXXX-b31b1b.svg)](https://arxiv.org/abs/26XX.XXXXX)
   ```
2. **更新 HF Space 描述** 加 arXiv link
3. **发 Twitter** 宣布 preprint + 获奖
4. **加到简历 / LinkedIn** / Add to resume
5. **Google Scholar** 会自动收录（建个 profile）/ Auto-indexed by Scholar

---

## ❓ 常见问题 / FAQ

**Q: 发 arXiv 影响后续投 NeurIPS/AAAI 吗？**
A: 不影响。arXiv preprint 不算正式 publication，所有主流会议都允许 arXiv 预印本 / Doesn't block. arXiv preprints are allowed by all major venues.

**Q: 我没有学术邮箱怎么办？**
A: 让有学术邮箱的队友（Xieyong @NWPU, Shadi @UAM, Phong @IMDEA）做 submitting author，你做 co-author / Use a teammate's academic email.

**Q: 拿不到 endorsement 怎么办？**
A: 用学术邮箱通常自动豁免。实在不行，arXiv 有 endorsement request 流程，或找认识的发过 arXiv 的人 / Academic email usually auto-exempts.

**Q: PDF 还是 LaTeX？**
A: 先用 PDF 快速发占位，投会议前再转 LaTeX 专业版（arXiv 支持版本更新）/ PDF first, LaTeX later.
