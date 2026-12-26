# Quick Start Guide: Qontinui CI/CD Integration

Get Qontinui tests running in your GitHub Actions CI/CD pipeline in under 5 minutes.

## Step 1: Copy Setup Action (30 seconds)

```bash
# From your repository root
mkdir -p .github/actions
cp -r ci-templates/github-actions/setup-qontinui .github/actions/
```

Or if you're using Qontinui as a dependency:

```yaml
# Use the remote action directly in your workflow
uses: qontinui/qontinui/ci-templates/github-actions/setup-qontinui@main
```

## Step 2: Choose a Workflow Template (1 minute)

Pick one based on your needs:

### For basic CI testing (recommended to start):
```bash
cp ci-templates/github-actions/qontinui-test.yml .github/workflows/
```

### For nightly comprehensive tests:
```bash
cp ci-templates/github-actions/qontinui-nightly.yml .github/workflows/
```

### For visual regression testing:
```bash
cp ci-templates/github-actions/qontinui-visual-regression.yml .github/workflows/
```

## Step 3: Create Test Configuration (2 minutes)

Copy an example:

```bash
mkdir -p tests
cp ci-templates/examples/ci-test-config.json tests/
```

The example describes `https://myapp.com`, and its images are drawings of buttons and
headings. Put in your own URLs and texts, and replace each image's `data` with a
base64-encoded PNG that you cut out of a screenshot of your application. Then check it:

```bash
# Does it load? This gives the same reasons as a run would
poetry run python -m qontinui.cli validate tests/ci-test-config.json

# Do the workflows get through the states? No browser is opened
QONTINUI_MOCK_MODE=true poetry run python -m qontinui.cli test tests/ci-test-config.json
```

Or begin with a small `tests/ci-test-config.json` of your own:

```json
{
  "version": "2.0.0",
  "metadata": {"name": "My CI Tests"},
  "states": [{"id": "closed", "name": "Browser closed", "isInitial": true}],
  "workflows": [
    {
      "id": "smoke-test",
      "name": "Quick Smoke Test",
      "version": "1.0.0",
      "actions": [
        {
          "id": "open",
          "type": "SHELL",
          "config": {
            "command": "google-chrome --no-first-run --app=https://myapp.com >/dev/null 2>&1 &"
          }
        },
        {"id": "wait", "type": "WAIT", "config": {"duration": 5000}},
        {
          "id": "capture",
          "type": "SCREENSHOT",
          "config": {
            "saveToFile": {
              "enabled": true,
              "directory": ".qontinui/screenshots",
              "filename": "home.png"
            }
          }
        }
      ],
      "connections": {}
    }
  ]
}
```

## Step 4: Commit and Push (1 minute)

```bash
git add .github/ tests/
git commit -m "Add Qontinui CI/CD integration"
git push
```

## Step 5: Create a Pull Request

Create a PR and watch your tests run automatically!

---

## What Happens Next?

1. **GitHub Actions triggers** the workflow on your PR
2. **Setup action** installs Python, Poetry, and Qontinui dependencies
3. **Virtual display** is configured (Xvfb on Linux)
4. **Qontinui runs** your test configuration
5. **Results are uploaded** as artifacts
6. **PR comment** is posted with test summary
7. **CI passes/fails** based on test results

---

## Example PR Comment

After your tests run, you'll see a comment like this:

```
## ✅ Qontinui Test Results

All tests passed!

| Metric | Count |
|--------|-------|
| Total | 5 |
| Passed | ✅ 5 |
| Failed | ❌ 0 |

View full results
```

---

## Next Steps

### Add More Tests

Add another object to `workflows` in `tests/ci-test-config.json`. Every workflow is run and
reported as a test of its own, and starts from the initial states.

### Enable Nightly Tests

```bash
cp ci-templates/github-actions/qontinui-nightly.yml .github/workflows/
cp ci-templates/examples/nightly-full-config.json tests/
```

Add `SLACK_WEBHOOK_URL` secret for notifications:
1. Settings → Secrets and variables → Actions
2. New repository secret
3. Name: `SLACK_WEBHOOK_URL`
4. Value: Your webhook URL from Slack

### Enable Visual Regression

```bash
cp ci-templates/github-actions/qontinui-visual-regression.yml .github/workflows/
cp ci-templates/examples/visual-regression-config.json tests/
```

Commit baseline screenshots:
```bash
mkdir -p .qontinui/screenshots/baseline
# Add your baseline screenshots to this directory
git add .qontinui/screenshots/baseline
git commit -m "Add visual regression baselines"
```

---

## Troubleshooting

### Tests timeout
- Increase workflow timeout: `timeout-minutes: 60`
- Increase the time each workflow may take: `--timeout 1800`

### Screenshots are blank
- Check Xvfb is running (setup action handles this)

### Pattern matching fails
- Use same resolution in CI as locally: `1920x1080x24`
- Lower the `threshold` of the state image, or `similarity` in an action's `searchOptions`

### Dependencies installation fails
- Check `poetry.lock` is committed
- Clear cache: Settings → Actions → Caches → Delete all
- Verify Python version matches: `python-version: '3.12'`

---

## Common Customizations

### Run on specific branches only
```yaml
on:
  push:
    branches: [ main, develop ]
  pull_request:
    branches: [ main ]
```

### Run on specific paths
```yaml
on:
  push:
    paths:
      - 'src/**'
      - 'tests/**'
```

### Run multiple Python versions
```yaml
strategy:
  matrix:
    python-version: ['3.12', '3.13']
```

### Disable PR comments
```yaml
# Remove or comment out the "Comment PR" step
```

---

## Getting Help

- **Full Documentation:** [README.md](README.md)
- **Issues:** [github.com/qontinui/qontinui/issues](https://github.com/qontinui/qontinui/issues)
- **Discord:** [discord.gg/qontinui](https://discord.gg/qontinui)

---

## What's in the Box?

This quick start gives you:

- ✅ Automated testing on every push/PR
- ✅ Test result artifacts for debugging
- ✅ PR comments with test summary
- ✅ Dependency caching for fast builds
- ✅ Virtual display for headless testing
- ✅ Coverage reporting (nightly)
- ✅ Slack notifications (nightly)
- ✅ Visual regression testing (optional)

You can enable more features by copying additional workflow templates!
