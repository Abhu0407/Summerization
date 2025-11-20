import { useState } from "react";
import { axiosInstance } from "../lib/axios";
import { Loader } from "lucide-react";
import toast from "react-hot-toast";

const FileSummarizationPage = () => {
  const [file, setFile] = useState(null);
  const [summaryId, setSummaryId] = useState(null);
  const [summary, setSummary] = useState("");
  const [refinedSummary, setRefinedSummary] = useState("");
  const [isSummarizing, setIsSummarizing] = useState(false);

  const [messages, setMessages] = useState([]);
  const [question, setQuestion] = useState("");
  const [isAsking, setIsAsking] = useState(false);

  const handleFileChange = (e) => {
    const f = e.target.files?.[0];
    if (!f) return;
    setFile(f);
  };

  const handleSummarize = async (e) => {
    e.preventDefault();
    if (!file) return;
    setIsSummarizing(true);
    setMessages([]);
    setSummaryId(null);
    try {
      const formData = new FormData();
      formData.append("file", file);
      const res = await axiosInstance.post("/summaries/file", formData, {
        headers: {
          "Content-Type": "multipart/form-data",
        },
      });
      setSummaryId(res.data.summaryId);
      setSummary(res.data.summary);
      setRefinedSummary(res.data.refinedSummary || "");
      toast.success("File summarized");
    } catch (error) {
      console.error(error);
      toast.error(error.response?.data?.message || "Failed to summarize file");
    } finally {
      setIsSummarizing(false);
    }
  };

  const handleAsk = async (e) => {
    e.preventDefault();
    if (!summaryId || !question.trim()) return;
    const userMessage = { role: "user", content: question };
    setMessages((prev) => [...prev, userMessage]);
    setQuestion("");
    setIsAsking(true);
    try {
      const res = await axiosInstance.post(`/summaries/${summaryId}/qa`, {
        question,
      });
      const assistantMessage = {
        role: "assistant",
        content: res.data.answer,
        id: res.data.id,
      };
      setMessages((prev) => [...prev, assistantMessage]);
    } catch (error) {
      console.error(error);
      toast.error(error.response?.data?.message || "Failed to get answer");
    } finally {
      setIsAsking(false);
    }
  };

  return (
    <div className="h-screen bg-base-200">
      <div className="flex items-center justify-center pt-20 px-4">
        <div className="bg-base-100 rounded-lg shadow-cl w-full max-w-6xl h-[calc(100vh-8rem)]">
          <div className="flex flex-col h-full rounded-lg overflow-hidden">
            <div className="border-b border-base-300 px-6 py-4 flex justify-between items-center">
              <h2 className="font-semibold text-lg">File Summarization</h2>
            </div>

            <div className="flex flex-1 overflow-hidden">
              <div className="w-1/2 border-r border-base-300 flex flex-col">
                <form onSubmit={handleSummarize} className="flex flex-col h-full">
                  <div className="p-4 space-y-4 flex-1 flex flex-col">
                    <input
                      type="file"
                      accept=".pdf,.ppt,.pptx,.doc,.docx"
                      className="file-input file-input-bordered file-input-sm w-full"
                      onChange={handleFileChange}
                    />
                    <p className="text-xs text-base-content/70">
                      Supported: PDF, PPT, PPTX, DOC, DOCX. The document will be processed by
                      the existing EZLearn summarization pipeline.
                    </p>
                  </div>
                  <div className="p-4 border-t border-base-300 flex justify-end">
                    <button
                      type="submit"
                      disabled={isSummarizing || !file}
                      className="btn btn-primary btn-sm"
                    >
                      {isSummarizing && <Loader className="w-4 h-4 mr-2 animate-spin" />}
                      Summarize
                    </button>
                  </div>
                </form>
              </div>

              <div className="w-1/2 flex flex-col">
                <div className="p-4 border-b border-base-300 overflow-y-auto max-h-56">
                  {summary && (
                    <div className="space-y-2">
                      <h3 className="font-semibold text-sm">Summary</h3>
                      <p className="text-sm whitespace-pre-wrap">{summary}</p>
                    </div>
                  )}
                  {refinedSummary && (
                    <div className="space-y-2 mt-4">
                      <h3 className="font-semibold text-sm">Educational Summary</h3>
                      <p className="text-sm whitespace-pre-wrap">{refinedSummary}</p>
                    </div>
                  )}
                  {!summary && (
                    <p className="text-sm text-base-content/70">
                      Upload and summarize a file to see results here, then ask questions
                      below.
                    </p>
                  )}
                </div>

                <div className="flex-1 flex flex-col">
                  <div className="flex-1 overflow-y-auto p-4 space-y-3">
                    {messages.map((m, idx) => (
                      <div
                        key={m.id || idx}
                        className={`chat ${m.role === "user" ? "chat-end" : "chat-start"
                          }`}
                      >
                        <div
                          className={`chat-bubble text-sm ${m.role === "user"
                              ? "chat-bubble-primary"
                              : "bg-base-200 text-base-content"
                            }`}
                        >
                          {m.content}
                        </div>
                      </div>
                    ))}
                    {isAsking && (
                      <div className="chat chat-start">
                        <div className="chat-bubble bg-base-200 text-base-content">
                          <Loader className="w-4 h-4 animate-spin" />
                        </div>
                      </div>
                    )}
                  </div>
                  <form
                    onSubmit={handleAsk}
                    className="p-4 border-t border-base-300 flex gap-2"
                  >
                    <input
                      type="text"
                      className="input input-bordered input-sm flex-1"
                      placeholder={
                        summaryId
                          ? "Ask a question about this document..."
                          : "Summarize a file first, then ask questions"
                      }
                      value={question}
                      onChange={(e) => setQuestion(e.target.value)}
                      disabled={!summaryId || isAsking}
                    />
                    <button
                      type="submit"
                      className="btn btn-sm"
                      disabled={!summaryId || isAsking || !question.trim()}
                    >
                      Ask
                    </button>
                  </form>
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};

export default FileSummarizationPage;


