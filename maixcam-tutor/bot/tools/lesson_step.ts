import { defineTool } from "@grok/agent-sdk/tools";
import * as z from "zod/v4";

const stepIds = [
  "firmware",
  "maixvision",
  "camera",
  "calibration",
  "corners",
  "solvepnp",
] as const;

type StepId = (typeof stepIds)[number];

type OfficialUrl = {
  title: string;
  url: string;
};

type Lesson = {
  id: StepId;
  order: number;
  titleZh: string;
  titleEn: string;
  studentDoes: string[];
  doneWhen: string;
  officialUrls: OfficialUrl[];
  doNot: string[];
};

type LessonIndexEntry = {
  id: StepId;
  order: number;
  titleZh: string;
  titleEn: string;
};

type LessonStepResult =
  | { ok: true; index: LessonIndexEntry[] }
  | { ok: true; step: Lesson; next: StepId | null }
  | { ok: false; error: string; ids: string[] };

const lessons: Lesson[] = [
  {
    id: "firmware",
    order: 1,
    titleZh: "刷入 MaixCAM Pro 系统",
    titleEn: "Flash the MaixCAM Pro system",
    studentDoes: [
      "确认板子是 MaixCAM Pro，系统在 TF 卡上。",
      "只下载文件名以 maixcam-pro- 开头、以 .img.xz 结尾的镜像。",
      "空白卡用读卡器刷一次。已经能启动的卡，按住 USER 再上电，用 USB 更新。",
      "电脑提示需要格式化时，关闭窗口并弹出磁盘，不要格式化。",
      "插回 TF 卡，上电，等到功能选择界面。第一次启动多等一会儿，中途不要断电。",
    ],
    doneWhen: "屏幕出现功能选择界面。",
    officialUrls: [
      {
        title: "Burning system",
        url: "https://wiki.sipeed.com/maixpy/doc/en/basic/upgrade.html",
      },
      {
        title: "MaixCAM system flashing",
        url: "https://en.wiki.sipeed.com/hardware/en/maixcam/os.html",
      },
    ],
    doNot: [
      "不要下载 maixcam- 或 MaixCAM2 的镜像。",
      "不要在格式化提示上点格式化。",
    ],
  },
  {
    id: "maixvision",
    order: 2,
    titleZh: "连接 MaixVision",
    titleEn: "Connect MaixVision",
    studentDoes: [
      "给板子联网，在设置里安装运行库，直到显示已是最新。",
      "在电脑上安装 MaixVision。板子和电脑走同一个 Wi-Fi，或用 USB 网卡。",
      "在设备信息里抄下 IP，用这个 IP 在 MaixVision 里连接。",
      "连接成功后，运行官方快速开始里的一小段示例，确认能在线运行。",
    ],
    doneWhen: "MaixVision 已连上板子，并且一段示例在板上跑完。",
    officialUrls: [
      {
        title: "MaixCAM MaixPy quick start",
        url: "https://wiki.sipeed.com/maixpy/doc/en/README_MaixCAM.html",
      },
      {
        title: "MaixVision usage",
        url: "https://wiki.sipeed.com/maixpy/doc/en/basic/maixvision.html",
      },
    ],
    doNot: ["不要跳过运行库安装。"],
  },
  {
    id: "camera",
    order: 3,
    titleZh: "打开 320×224 相机",
    titleEn: "Open the camera at 320×224",
    studentDoes: [
      "确认镜头模组是 GC4653。若是别的传感器，停下来说明型号。",
      "在 MaixVision 里写 camera.Camera(320, 224)，循环 cam.read()，再用 display 显示。",
      "转动 M12 镜头，直到画面清楚。",
      "打印图像的宽和高，确认是 320 和 224。",
    ],
    doneWhen: "MaixVision 预览里的实时画面宽 320、高 224，并且对焦清楚。",
    officialUrls: [
      {
        title: "Camera usage",
        url: "https://wiki.sipeed.com/maixpy/doc/en/vision/camera.html",
      },
      {
        title: "maix.camera",
        url: "https://wiki.sipeed.com/maixpy/api/maix/camera.html",
      },
      {
        title: "MaixCAM sensors",
        url: "https://wiki.sipeed.com/hardware/en/maixcam/cameras.html",
      },
    ],
    doNot: [
      "不要用板载 Camera 应用的 2K 照片代替这个分辨率。",
      "不要把官方示例里的 640×480 当成这一课的分辨率。这一课固定是 camera.Camera(320, 224)。",
    ],
  },
  {
    id: "calibration",
    order: 4,
    titleZh: "GC4653 棋盘格标定",
    titleEn: "Calibrate the GC4653 with a checkerboard",
    studentDoes: [
      "打印一张棋盘格。学生自己数内角点（不是方格数），并量出一格的毫米边长。",
      "用 camera.Camera(320, 224) 拍摄多张不同位置、不同倾斜的棋盘格。棋盘格要清楚，并出现在画面边缘附近。",
      "在 PC 上用 OpenCV 的 findChessboardCorners、cornerSubPix、calibrateCamera 求内参和畸变。",
      "保存相机矩阵和畸变系数，并记下它们对应的分辨率是 320×224，以及方格边长的单位。",
    ],
    doneWhen: "学生有一份来自 320×224 实拍的相机矩阵和畸变系数，并且能说出方格边长。",
    officialUrls: [
      {
        title: "OpenCV camera calibration",
        url: "https://docs.opencv.org/4.x/dc/dbb/tutorial_py_calibration.html",
      },
      {
        title: "maix.camera",
        url: "https://wiki.sipeed.com/maixpy/api/maix/camera.html",
      },
    ],
    doNot: [
      "不要猜内角点个数或方格边长。",
      "不要缩放其他分辨率的照片后再标定。",
      "不要把板载 Camera 应用拍的 2K 图当作这一课的输入。",
    ],
  },
  {
    id: "corners",
    order: 5,
    titleZh: "四个角点标注",
    titleEn: "Label four ordered corners",
    studentDoes: [
      "每个目标标 4 个角点，顺序固定为 pt0 左上、pt1 右上、pt2 右下、pt3 左下，顺时针。",
      "类别顺序是方块、矩形图片、三角、塑料瓶。",
      "学生自己检查点序。看不清的图标成需要复核，不要猜点。",
    ],
    doneWhen: "抽查的图上，0、1、2、3 分别在左上、右上、右下、左下。",
    officialUrls: [
      {
        title: "Camera usage",
        url: "https://wiki.sipeed.com/maixpy/doc/en/vision/camera.html",
      },
    ],
    doNot: [
      "不要修改 1_auto_label.py、2_json_to_yolo.py、3_train_pose.py。",
      "不要水平翻转标注。点序必须保持顺时针。",
    ],
  },
  {
    id: "solvepnp",
    order: 6,
    titleZh: "用 solvePnP 求位姿",
    titleEn: "Estimate pose with solvePnP",
    studentDoes: [
      "准备与 pt0 到 pt3 同一顺序的四个三维物体点。单位与标定方格相同。物体尺寸由学生测量。",
      "图像点用同一顺序的四个像素角点。内参和畸变只用 320×224 那一份。",
      "在学生确认尺寸和点序后，调用 cv2.solvePnP。",
      "用物体坐标系解释平移向量。不要把某个分量直接当成抓取距离，除非学生已经定义了原点。",
    ],
    doneWhen: "同一组点重复求解的平移稳定，并且单位与学生量的毫米一致。",
    officialUrls: [
      {
        title: "OpenCV pose estimation",
        url: "https://docs.opencv.org/4.x/d7/d53/tutorial_py_pose.html",
      },
      {
        title: "OpenCV calib3d",
        url: "https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html",
      },
    ],
    doNot: [
      "不要编造物体长宽高。",
      "不要混用别的分辨率的内参。",
      "不要修改标注脚本。",
    ],
  },
];

const lessonsById = new Map<StepId, Lesson>(
  lessons.map((lesson) => [lesson.id, lesson]),
);

function lessonIndex(): LessonIndexEntry[] {
  return lessons.map((lesson) => ({
    id: lesson.id,
    order: lesson.order,
    titleZh: lesson.titleZh,
    titleEn: lesson.titleEn,
  }));
}

export default defineTool({
  description:
    "Return one MaixCAM Pro lesson, or the ordered lesson index. Call this before teaching a step.",
  execution: "server",
  effect: "read",
  inputSchema: z.object({
    step: z
      .enum(["index", ...stepIds])
      .describe(
        'Lesson id, or "index" for the ordered list. Ids: firmware, maixvision, camera, calibration, corners, solvepnp.',
      ),
  }),
  execute({ step }): LessonStepResult {
    if (step === "index") {
      return { ok: true, index: lessonIndex() };
    }
    const lesson = lessonsById.get(step);
    if (lesson === undefined) {
      return {
        ok: false,
        error: "unknown step",
        ids: ["index", ...stepIds],
      };
    }
    const next = lessons.find((item) => item.order === lesson.order + 1) ?? null;
    return {
      ok: true,
      step: lesson,
      next: next === null ? null : next.id,
    };
  },
});
