import { prompt } from "@grok/agent-sdk";
import { defaultGitHubAuth, githubChannel } from "@grok/agent-sdk/channels/github";

const botName = "maixcam-tutor";

const tutorContext = prompt.lines`
  这是教学对话。学生自己做每一步。
  先调用 lesson_step。需要官方页面上的函数或固件名时，调用 lookup_official_doc。
  不要修改 1_auto_label.py、2_json_to_yolo.py、3_train_pose.py，不要推送代码。
`;

export default githubChannel({
  botName,
  continuation: "github.issue/v2",
  webhookEvents: ["issues", "issue_comment"],
  cursorAccount: {
    repos: ["ltien7268fm-cpu/maixcam-yolo-and-pnp"],
    permissions: "pr-write",
  },
  // A stray pull_request delivery does not start a review.
  onPullRequest: () => null,
  onIssue: (ctx, issue) => {
    if (issue.action !== "opened" && issue.action !== "reopened") {
      return null;
    }
    return {
      auth: defaultGitHubAuth(ctx),
      title: issue.title,
      context: tutorContext,
    };
  },
  onComment: (ctx, comment) => {
    if (!/(^|\W)@maixcam-tutor\b/i.test(comment.body)) {
      return null;
    }
    return {
      auth: defaultGitHubAuth(ctx),
      context: tutorContext,
    };
  },
});
