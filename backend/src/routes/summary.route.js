import express from "express";
import { protectRoute } from "../middleware/auth.middleware.js";
import {
  summarizeText,
  summarizeFile,
  listSummaries,
  getSummary,
  askQuestion,
  listQAForSummary,
} from "../controllers/summary.controller.js";
import multer from "multer";
import path from "path";
import fs from "fs";

const router = express.Router();

const uploadsDir = path.resolve(process.cwd(), "uploads");
if (!fs.existsSync(uploadsDir)) {
  fs.mkdirSync(uploadsDir, { recursive: true });
}

const storage = multer.diskStorage({
  destination: function (req, file, cb) {
    cb(null, uploadsDir);
  },
  filename: function (req, file, cb) {
    const uniqueSuffix = Date.now() + "-" + Math.round(Math.random() * 1e9);
    cb(null, uniqueSuffix + "-" + file.originalname);
  },
});

const upload = multer({
  storage,
  fileFilter: (req, file, cb) => {
    const allowed = [
      "application/pdf",
      "application/vnd.ms-powerpoint",
      "application/vnd.openxmlformats-officedocument.presentationml.presentation",
      "application/msword",
      "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ];
    if (allowed.includes(file.mimetype)) {
      cb(null, true);
    } else {
      cb(new Error("Unsupported file type"));
    }
  },
});

router.post("/text", protectRoute, summarizeText);
router.post("/file", protectRoute, upload.single("file"), summarizeFile);

router.get("/", protectRoute, listSummaries);
router.get("/:id", protectRoute, getSummary);

router.get("/:id/qa", protectRoute, listQAForSummary);
router.post("/:id/qa", protectRoute, askQuestion);

export default router;


