/* Native double-buffered weight storage. JavaScript builds this graph once. */
(function (root) {
  'use strict';
  const { BLOCK, RATE } = root.AudioLearner;
  const WARMUP = 2;
  // The deep network's shared backward graph needs more settling than the
  // minimal recurrence probe. The complete update audit checks this setting.
  const QUANTA_PER_STEP = 6;
  const OBSERVATION_PHASE = 1;
  const captureQuantum = step => WARMUP + QUANTA_PER_STEP * step + OBSERVATION_PHASE;

  function phaseSignal(graph, pattern, startQuantum) {
    const buffer = graph.context.createBuffer(1, pattern.length * BLOCK, RATE);
    const data = buffer.getChannelData(0);
    pattern.forEach((value, i) => data.fill(value, i * BLOCK, (i + 1) * BLOCK));
    const source = graph.add(graph.context.createBufferSource());
    source.buffer = buffer;
    source.loop = true;
    source.start(startQuantum * BLOCK / RATE);
    return source;
  }

  function makeBank(graph, parameters, bankSize) {
    const memories = [], writers = [], weights = [];
    for (let base = 0; base < parameters; base += bankSize) {
      const channels = Math.min(bankSize, parameters - base);
      const memory = graph.add(graph.context.createDelay(BLOCK / RATE));
      // Firefox enforces the cyclic minimum; Chromium contributes a cached-bus
      // quantum. An explicit extra quantum is incompatible with the tested Blink.
      memory.delayTime.value = 0;
      memory.channelCount = channels;
      const writer = graph.add(graph.context.createChannelMerger(channels));
      const reader = graph.add(graph.context.createChannelSplitter(channels));
      writer.connect(memory);
      memory.connect(reader);
      memories.push(memory);
      writers.push(writer);
      for (let channel = 0; channel < channels; channel++) {
        const lane = graph.add(graph.context.createGain());
        reader.connect(lane, channel, 0);
        weights.push(lane);
      }
    }
    return { memories, writers, weights };
  }

  function combineTriggers(graph, nodes) {
    if (nodes.length === 1) return nodes[0];
    const next = [];
    for (let base = 0; base < nodes.length; base += 32) {
      const group = nodes.slice(base, base + 32);
      const merger = graph.add(graph.context.createChannelMerger(group.length));
      group.forEach((node, channel) => node.connect(merger, 0, channel));
      next.push(merger);
    }
    return next.length === 1 ? next[0] : combineTriggers(graph, next);
  }

  function createState(graph, initialWeights, { bankSize = 32 } = {}) {
    if (!initialWeights.length || !Array.from(initialWeights).every(Number.isFinite)) {
      throw new Error('Supply a nonempty finite initial weight vector.');
    }
    if (!Number.isInteger(bankSize) || bankSize < 1 || bankSize > 32) {
      throw new Error('The native state bank size must be an integer from 1 to 32.');
    }
    const a = makeBank(graph, initialWeights.length, bankSize);
    const b = makeBank(graph, initialWeights.length, bankSize);
    // Repeat the same candidate while A and the example are held fixed. Shared
    // forward/gradient nodes can expose their prior cached bus during the first
    // recursive pull. Settling quanta refresh that bus before the copy phase.
    const compute = phaseSignal(graph, Array.from({ length: QUANTA_PER_STEP }, (_, i) => i < QUANTA_PER_STEP - 1 ? 1 : 0), WARMUP);
    const copy = phaseSignal(graph, Array.from({ length: QUANTA_PER_STEP }, (_, i) => i === QUANTA_PER_STEP - 1 ? 1 : 0), WARMUP);
    const holdA = graph.sum(graph.constant(1), graph.scale(copy, -1));
    const holdB = graph.sum(graph.constant(1), graph.scale(compute, -1));
    const connect = (node, bank, i) => node.connect(bank.writers[Math.floor(i / bankSize)], 0, i % bankSize);

    // Quanta 0 and 1 initialize A and allow state to settle. Thereafter:
    // Each cycle starts at q=WARMUP+QUANTA_PER_STEP*k. A holds while B
    // repeatedly computes the candidate; the last quantum copies B into A.
    // The observation quantum is one quantum after the next cycle begins.
    a.weights.forEach((weight, i) => {
      connect(graph.sum(
        graph.multiply(weight, holdA),
        graph.multiply(b.weights[i], copy),
        graph.pulse(initialWeights[i])
      ), a, i);
    });

    let connected = false;
    let triggerNode;
    return {
      weights: a.weights,
      memories: [...a.memories, ...b.memories],
      warmup: WARMUP,
      quantaPerStep: QUANTA_PER_STEP,
      captureQuantum,
      connectUpdates(updates) {
        if (connected) throw new Error('Native state updates are already connected.');
        if (updates.length !== initialWeights.length) throw new Error('Supply one native update signal per weight.');
        connected = true;
        updates.forEach((next, i) => {
          connect(graph.sum(
            graph.multiply(b.weights[i], holdB),
            graph.multiply(next, compute)
          ), b, i);
        });
      },
      trigger() {
        if (!triggerNode) triggerNode = combineTriggers(graph, [...a.memories, ...b.memories]);
        return triggerNode;
      }
    };
  }

  root.StreamState = { createState, WARMUP, QUANTA_PER_STEP, OBSERVATION_PHASE, captureQuantum };
})(globalThis);
