import mongoose from "mongoose";

const summarySchema = new mongoose.Schema(
  {
    user: {
      type: mongoose.Schema.Types.ObjectId,
      ref: "User",
      required: true,
    },
    type: {
      type: String,
      enum: ["text", "file"],
      required: true,
    },
    title: {
      type: String,
    },
    originalText: {
      type: String,
    },
    file: {
      type: mongoose.Schema.Types.ObjectId,
      ref: "Document",
    },
    fileHash: {
      type: String,
      required: true,
    },
    summary: {
      type: String,
      required: true,
    },
    refinedSummary: {
      type: String,
    },
  },
  { timestamps: true }
);

const Summary = mongoose.model("Summary", summarySchema);

export default Summary;


