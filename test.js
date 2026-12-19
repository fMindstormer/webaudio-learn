(async () => {
  const summaries = [];
  const start = [.6, -.5, .1, .7, .1];
  const cases = [
    { name: 'one-update', steps: 1, initialWeights: start },
    { name: 'zero-rate', steps: 32, learningRate: 0, initialWeights: start },
    { name: 'xor-known-seed', steps: 5000, initialWeights: start },
    { name: 'xnor-known-seed', steps: 5000, initialWeights: start, labels: [1,0,0,1] },
    ...Array.from({ length: 10 }, (_, seed) => ({ name: `xor-random-${seed}`, steps: 5000, seed })),
  ];
  try {
    for (const options of cases) {
      const result = await AudioLearner.train(options);
      const { trace, ...summary } = result;
      const expectedLearning = options.steps >= 1000;
      const checksPassed = result.passed && (!expectedLearning || result.finalLoss < 0.000001)
        && (options.learningRate !== 0 || result.finalWeights.every((w, i) => w === result.initialWeights[i]));
      summaries.push({ name: options.name, ...summary, firstSnapshots: trace.slice(0, 4), checksPassed });
      document.getElementById('status').textContent = JSON.stringify(summaries, null, 2);
      await BrowserReports.progress(summaries.at(-1));
    }
    const report = { ok: summaries.every(r => r.checksPassed), cases: summaries };
    document.getElementById('status').textContent = JSON.stringify(report, null, 2);
    await BrowserReports.finish(report);
  } catch (error) {
    const result = { ok: false, error: error.stack, cases: summaries };
    document.getElementById('status').textContent = JSON.stringify(result, null, 2);
    await BrowserReports.finish(result);
  }
})();
