import { defineEval } from "@grok/agent-sdk/evals";

export default defineEval({
  tags: ["smoke"],
  description: "The tutor loads the camera lesson before teaching it.",
  async test(t) {
    await t.send("我是新手。请用 lesson_step 取出 camera 这一课，只讲这一课。");
    t.succeeded();
    t.calledTool("lesson_step");
  },
});
