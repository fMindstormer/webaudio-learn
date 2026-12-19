# Publishing Audio / Learn 0.2.0

Suggested repository name is `webaudio-learn`.

> Train 128 neurons inside a browser’s audio engine. Hear them learn an echo and verify every weight update.

Suggested topics include `web-audio`, `machine-learning`, `unconventional-computing`, `neural-network`, `digital-signal-processing` and `javascript`.

## Check the candidate

1. Check the public checkout with `git status --short --branch` and review both author and committer emails with `git log --format='%h %an <%ae> %cn <%ce>'`. Use only the intended public history.
2. Run `npm test` with Node 22 or newer. The same checks run in GitHub Actions. No packages need installation.
3. Run `python3 serve.py`. Open [the studio](http://127.0.0.1:8765/) in Chromium and Firefox. Run both tours. The second should finish near silence and offer **Try the harder mix**. Check Stop, Loop, the slider, Keys, measurement download and WAV export.
4. Run [the native suite](http://127.0.0.1:8765/studio-test.html) in each browser. Check for 160 correct delay decisions and six musical cases. The [experiment notes](STUDIO.md) describe the separate WebKit limitation. Check the deep echo replay, classifier recording and XOR page too.

## Publish when approved

1. Create an empty repository and push only the reviewed public `main`. Confirm that Checks passes.
2. Serve the root of `main` with GitHub Pages. The site uses relative paths and includes `.nojekyll`.
3. Verify the actual project URL in a fresh tab. Check both tours, the diagram, all navigation and the recorded audio under that URL. Add the verified URL as **Try the live demo** at the start of the README links, in the release notes and as the repository website.
4. Commit the link update, push and wait for Checks. Tag that reviewed commit `v0.2.0`. Use [the release notes](RELEASE-0.2.0.md) for the release body.
5. If attaching a ZIP, regenerate it from the exact tag. Keep the checksum alongside it.

```sh
mkdir -p release
git archive --format=zip --prefix=webaudio-learn-0.2.0/ -o release/webaudio-learn-0.2.0.zip v0.2.0
(cd release && shasum -a 256 webaudio-learn-0.2.0.zip > SHA256SUMS && shasum -a 256 -c SHA256SUMS)
```

## Future measurements

Keep experimental reports separate from the shipped measurements. Run `npm run build:info` after a core change. Capture fresh native reports for the updated source and repeat the independent checks. Never assign a new fingerprint to an earlier measurement. Retain failed numerical audits in `diagnostics/`.
