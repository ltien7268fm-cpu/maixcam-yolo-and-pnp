import { defineAgent, emptyFs } from "@grok/agent-sdk";

export default defineAgent({
  description:
    "Hands-on MaixCAM Pro tutor. The student performs every firmware, camera, calibration, labeling, and solvePnP step.",
  model: {
    id: "grok-4.7",
    params: [
      { id: "reasoning_effort", value: "high" },
      { id: "fast", value: "true" },
    ],
  },
  // No host-disk tools. The student edits code; this agent only teaches.
  fs: emptyFs(),
  skills: false,
  tools: [],
});
