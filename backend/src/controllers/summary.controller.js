import Summary from "../models/summary.model.js";
import Document from "../models/document.model.js";
import QAEntry from "../models/qa.model.js";
import { spawn } from "child_process";
import path from "path";
import fs from "fs";
import crypto from "crypto";

const EZLEARN_ROOT = path.resolve(process.cwd(), "../EZLearn-main");

const runPythonTask = (args, inputText = null) => {
  return new Promise((resolve, reject) => {
    const pythonPath = process.env.PYTHON_PATH || "python";
    const scriptPath = path.join(EZLEARN_ROOT, "api_cli.py");

    const child = spawn(pythonPath, [scriptPath, ...args], {
      cwd: EZLEARN_ROOT,
    });

    let stdout = "";
    let stderr = "";

    child.stdout.on("data", (data) => {
      stdout += data.toString();
    });

    child.stderr.on("data", (data) => {
      stderr += data.toString();
    });

    child.on("error", (err) => {
      reject(err);
    });

    child.on("close", (code) => {
      if (code !== 0) {
        return reject(new Error(stderr || `Python exited with code ${code}`));
      }
      try {
        const parsed = JSON.parse(stdout);
        resolve(parsed);
      } catch (e) {
        reject(new Error(`Failed to parse Python output: ${e.message} - ${stdout}`));
      }
    });

    if (inputText) {
      child.stdin.write(inputText);
      child.stdin.end();
    }
  });
};

const computeFileHash = (filePath) => {
  return new Promise((resolve, reject) => {
    const hash = crypto.createHash("sha256");
    const stream = fs.createReadStream(filePath);
    stream.on("data", (data) => hash.update(data));
    stream.on("error", reject);
    stream.on("end", () => {
      resolve(hash.digest("hex").slice(0, 16));
    });
  });
};

export const summarizeText = async (req, res) => {
  const { text, title } = req.body;
  const userId = req.user._id;

  try {
    if (!text || !text.trim()) {
      return res.status(400).json({ message: "Text is required" });
    }

    const result = await runPythonTask(["summarize-text"], text);

    const summaryDoc = await Summary.create({
      user: userId,
      type: "text",
      title: title || "Text summary",
      originalText: text,
      fileHash: result.file_hash,
      summary: result.summary,
      refinedSummary: result.refined_summary,
    });

    res.status(201).json({
      summaryId: summaryDoc._id,
      summary: summaryDoc.summary,
      refinedSummary: summaryDoc.refinedSummary,
    });
  } catch (error) {
    console.error("Error in summarizeText:", error);
    res.status(500).json({ message: "Failed to summarize text" });
  }
};

export const summarizeFile = async (req, res) => {
  const userId = req.user._id;

  try {
    if (!req.file) {
      return res.status(400).json({ message: "File is required" });
    }

    const { originalname, mimetype, size, path: storagePath } = req.file;
    const fileHash = await computeFileHash(storagePath);

    const existingSummary = await Summary.findOne({
      user: userId,
      type: "file",
      fileHash,
    }).populate("file", "_id originalFilename");

    if (existingSummary) {
      fs.unlink(storagePath, () => {});
      return res.status(200).json({
        summaryId: existingSummary._id,
        summary: existingSummary.summary,
        refinedSummary: existingSummary.refinedSummary,
        documentId: existingSummary.file?._id,
        cached: true,
      });
    }

    const result = await runPythonTask(["summarize-file", "--path", storagePath]);

    const document = await Document.create({
      user: userId,
      originalFilename: originalname,
      mimeType: mimetype,
      size,
      storagePath,
      fileHash: result.file_hash,
      extractedText: result.cleaned_text,
    });

    const summaryDoc = await Summary.create({
      user: userId,
      type: "file",
      title: originalname,
      file: document._id,
      fileHash: result.file_hash,
      summary: result.summary,
      refinedSummary: result.refined_summary,
    });

    res.status(201).json({
      summaryId: summaryDoc._id,
      summary: summaryDoc.summary,
      refinedSummary: summaryDoc.refinedSummary,
      documentId: document._id,
    });
  } catch (error) {
    console.error("Error in summarizeFile:", error);
    res.status(500).json({ message: "Failed to summarize file" });
  }
};

export const listSummaries = async (req, res) => {
  const userId = req.user._id;

  try {
    const summaries = await Summary.find({ user: userId })
      .sort({ createdAt: -1 })
      .populate("file", "originalFilename");

    res.status(200).json(
      summaries.map((s) => ({
        id: s._id,
        type: s.type,
        title: s.title,
        createdAt: s.createdAt,
        fileName: s.file?.originalFilename || null,
      }))
    );
  } catch (error) {
    console.error("Error in listSummaries:", error);
    res.status(500).json({ message: "Failed to fetch summaries" });
  }
};

export const getSummary = async (req, res) => {
  const userId = req.user._id;
  const { id } = req.params;

  try {
    const summary = await Summary.findOne({ _id: id, user: userId }).populate(
      "file",
      "originalFilename"
    );
    if (!summary) {
      return res.status(404).json({ message: "Summary not found" });
    }

    res.status(200).json({
      id: summary._id,
      type: summary.type,
      title: summary.title,
      summary: summary.summary,
      refinedSummary: summary.refinedSummary,
      fileName: summary.file?.originalFilename || null,
      createdAt: summary.createdAt,
    });
  } catch (error) {
    console.error("Error in getSummary:", error);
    res.status(500).json({ message: "Failed to fetch summary" });
  }
};

export const askQuestion = async (req, res) => {
  const userId = req.user._id;
  const { id } = req.params;
  const { question } = req.body;

  try {
    if (!question || !question.trim()) {
      return res.status(400).json({ message: "Question is required" });
    }

    const summary = await Summary.findOne({ _id: id, user: userId });
    if (!summary) {
      return res.status(404).json({ message: "Summary not found" });
    }

    const result = await runPythonTask(
      ["answer-question", "--file-hash", summary.fileHash],
      question
    );

    const qa = await QAEntry.create({
      user: userId,
      summary: summary._id,
      question,
      answer: result.answer,
    });

    res.status(201).json({
      id: qa._id,
      question: qa.question,
      answer: qa.answer,
      createdAt: qa.createdAt,
    });
  } catch (error) {
    console.error("Error in askQuestion:", error);
    res.status(500).json({ message: "Failed to answer question" });
  }
};

export const listQAForSummary = async (req, res) => {
  const userId = req.user._id;
  const { id } = req.params;

  try {
    const summary = await Summary.findOne({ _id: id, user: userId });
    if (!summary) {
      return res.status(404).json({ message: "Summary not found" });
    }

    const entries = await QAEntry.find({ summary: id, user: userId }).sort({
      createdAt: 1,
    });

    res.status(200).json(
      entries.map((e) => ({
        id: e._id,
        question: e.question,
        answer: e.answer,
        createdAt: e.createdAt,
      }))
    );
  } catch (error) {
    console.error("Error in listQAForSummary:", error);
    res.status(500).json({ message: "Failed to fetch Q&A" });
  }
};


