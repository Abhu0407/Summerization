import mongoose from "mongoose";

const qaSchema = new mongoose.Schema(
  {
    user: {
      type: mongoose.Schema.Types.ObjectId,
      ref: "User",
      required: true,
    },
    summary: {
      type: mongoose.Schema.Types.ObjectId,
      ref: "Summary",
      required: true,
    },
    question: {
      type: String,
      required: true,
    },
    answer: {
      type: String,
      required: true,
    },
  },
  { timestamps: true }
);

const QAEntry = mongoose.model("QAEntry", qaSchema);

export default QAEntry;


