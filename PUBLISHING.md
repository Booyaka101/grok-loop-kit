# Publishing checklist

Both packages build to valid, installable artifacts locally. Publishing can be run
from an authenticated workstation (`npm publish`, `twine upload`) or via tag push.

## npm (`grok-loop-kit`)

Verified locally:
- `npm run typecheck` (clean with `strict: true`)
- `npm run build` (CJS + ESM + `.d.ts` / `.d.cts`)
- `npm test` (33/33)
- `npm pack --dry-run` (18 files: `dist/`, `README.md`, `CHANGELOG.md`, `LICENSE`, `package.json`)

To publish:
```bash
npm run build
npm publish --access public
```
Notes:
- LangChain is an **optional peer** (`@langchain/core >=0.3.0 <2`); consumers only need it for `grok-loop-kit/langgraph`.
- `exports` map ships both `.` and `./langgraph` with types for CJS and ESM.

## PyPI (`grok-loop-kit`)

Verified locally:
- `python -m build` produces `grok_loop_kit-1.2.0-py3-none-any.whl` and `.tar.gz`
- `python -m twine check dist/*` passes on both artifacts
- Clean-venv wheel install imports `GrokLoopClient` and `AsyncGrokLoopClient` with zero dependencies and raises a guarded `ImportError` on `GrokLoopChatModel` unless `grok-loop-kit[langchain]` is installed
- `python test_loop.py` passes (both base zero-dependency and `langchain-core` environments)
- Ships `py.typed`

To publish:
```bash
cd python
python -m build
python -m twine check dist/*
python -m twine upload --non-interactive dist/grok_loop_kit-1.2.0-py3-none-any.whl dist/grok_loop_kit-1.2.0.tar.gz
```

## Live verification (BYOK)
- `scripts/smoke-live.mjs`, `scripts/hardtest-live.mjs`, `scripts/langgraph-live.mjs`, and `python/smoke_live.py` default to `grok-4.7` and require a funded `XAI_API_KEY` or `GROK_API_KEY`.

## Before release
- [ ] Confirm CI matrix (Node 20/22/24/26, Python 3.9/3.11/3.12/3.13/3.14) and Guards pass on PR head and `main`.
- [ ] Tag the release (`v1.2.0`) and confirm `CHANGELOG.md`.
- [ ] Publish to npm and PyPI, then verify live registry metadata.
