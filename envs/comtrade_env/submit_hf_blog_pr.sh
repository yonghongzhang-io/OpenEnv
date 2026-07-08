#!/bin/bash
# Submit ComtradeBench blog post to huggingface/blog via GitHub PR.
# Prerequisites: gh CLI installed and logged in (gh auth login).
#
# Usage: bash submit_hf_blog_pr.sh

set -e

UPSTREAM="huggingface/blog"
FORK_USER="$(gh api user --jq .login)"
FORK="${FORK_USER}/blog"
BRANCH="comtradebench-openenv-benchmark"
SRC_DIR="$(cd "$(dirname "$0")" && pwd)/hf-blog-pr"
WORK_DIR="/tmp/hf-blog-fork"

echo "=== Submitting ComtradeBench blog to ${UPSTREAM} ==="
echo "Fork target: ${FORK}"

# Step 1: Fork the upstream repo (no-op if fork already exists)
if ! gh repo view "${FORK}" >/dev/null 2>&1; then
    echo "Forking ${UPSTREAM} -> ${FORK} ..."
    gh repo fork "${UPSTREAM}" --clone=false
else
    echo "Fork ${FORK} already exists."
fi

# Step 2: Clone fork (or refresh)
rm -rf "${WORK_DIR}"
git clone "https://github.com/${FORK}.git" "${WORK_DIR}"
cd "${WORK_DIR}"

# Sync with upstream main
git remote add upstream "https://github.com/${UPSTREAM}.git" 2>/dev/null || true
git fetch upstream main
git checkout -B "${BRANCH}" upstream/main

# Step 3: Copy blog post + assets
cp "${SRC_DIR}/comtradebench.md" .
mkdir -p assets/comtradebench
cp "${SRC_DIR}/assets/comtradebench/"*.png assets/comtradebench/

# Step 4: Add and commit
git add comtradebench.md assets/comtradebench/
git commit -m "Add ComtradeBench: An OpenEnv Benchmark for Reliable LLM Tool-Use

ComtradeBench is an OpenEnv-native benchmark that evaluates whether LLM agents
can execute multi-step API workflows reliably under adversarial conditions:
pagination, duplicates, rate limits, server errors, page drift, totals traps,
and adaptive adversaries.

Key contributions:
- 10 procedurally-generated tasks (T1-T9 + adaptive variant)
- 6-dimension scoring with anti-gaming governance gates
- 5 LLM evaluations (Kimi K2.5, Claude Sonnet 4.6, GPT-5, Llama 3.3 70B, Qwen2.5-7B)
- Full GRPO training pipeline with reproducible rollouts
- Latent GRPO bug found and fixed (silent policy/actor desync)

Submitted as part of AgentBeats Phase 2 OpenEnv Challenge."

# Step 5: Push branch
git push -u origin "${BRANCH}" --force

# Step 6: Create the PR
PR_URL=$(gh pr create \
    --repo "${UPSTREAM}" \
    --base main \
    --head "${FORK_USER}:${BRANCH}" \
    --title "ComtradeBench: An OpenEnv Benchmark for Reliable LLM Tool-Use Under Adversarial Conditions" \
    --body "## Summary

This PR adds a new community blog post: **ComtradeBench**, an OpenEnv-native benchmark for evaluating reliable LLM tool-use under adversarial API conditions.

The post documents the design of a 10-task benchmark, results from 5 frontier and open-source LLMs, a full GRPO training pipeline, and a latent GRPO bug discovery (silent policy/actor desync).

## Resources

- **Live Space**: https://huggingface.co/spaces/yonghongzhang/comtrade-env
- **GitHub**: https://github.com/yonghongzhang-io/comtrade-openenv
- **OpenEnv Framework**: https://github.com/meta-pytorch/OpenEnv

## Author

Member of [blog-explorers](https://huggingface.co/blog-explorers).

Submitted as part of AgentBeats Phase 2 OpenEnv Challenge.")

echo ""
echo "=== PR Created ==="
echo "${PR_URL}"
