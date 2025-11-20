import { useEffect, useState } from "react";
import { axiosInstance } from "../lib/axios";
import { Loader } from "lucide-react";
import toast from "react-hot-toast";

const PastSummariesPage = () => {
  const [summaries, setSummaries] = useState([]);
  const [isLoading, setIsLoading] = useState(true);
  const [selectedId, setSelectedId] = useState(null);
  const [selectedSummary, setSelectedSummary] = useState(null);
  const [isLoadingSummary, setIsLoadingSummary] = useState(false);

  const [messages, setMessages] = useState([]);
  const [question, setQuestion] = useState("");
  const [isAsking, setIsAsking] = useState(false);

  useEffect(() => {
    const fetchSummaries = async () => {
      try {
        const res = await axiosInstance.get("/summaries");
        setSummaries(res.data);
      } catch (error) {
        console.error(error);
        toast.error(error.response?.data?.message || "Failed to load summaries");
      } finally {
        setIsLoading(false);
      }
    };

    fetchSummaries();
  }, []);

  const selectSummary = async (id) => {
    setSelectedId(id);
    setIsLoadingSummary(true);
    setMessages([]);
    try {
      const [summaryRes, qaRes] = await Promise.all([
        axiosInstance.get(`/summaries/${id}`),
        axiosInstance.get(`/summaries/${id}/qa`),
      ]);
      setSelectedSummary(summaryRes.data);
      const loadedMessages = [];
      qaRes.data.forEach((entry) => {
        loadedMessages.push({ role: "user", content: entry.question, id: entry.id + "-q" });
        loadedMessages.push({
          role: "assistant",
          content: entry.answer,
          id: entry.id + "-a",
        });
      });
      setMessages(loadedMessages);
    } catch (error) {
      console.error(error);
      toast.error(error.response?.data?.message || "Failed to load summary");
    } finally {
      setIsLoadingSummary(false);
    }
  };

  const handleAsk = async (e) => {
    e.preventDefault();
    if (!selectedId || !question.trim()) return;
    const userMessage = { role: "user", content: question };
    setMessages((prev) => [...prev, userMessage]);
    setQuestion("");
    setIsAsking(true);
    try {
      const res = await axiosInstance.post(`/summaries/${selectedId}/qa`, {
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
              <h2 className="font-semibold text-lg">Past Summaries</h2>
            </div>

            <div className="flex flex-1 overflow-hidden">
              <div className="w-1/3 border-r border-base-300 flex flex-col">
                <div className="p-4 border-b border-base-300 flex items-center justify-between">
                  <span className="text-sm font-medium">Your summaries</span>
                  {isLoading && <Loader className="w-4 h-4 animate-spin" />}
                </div>
                <div className="flex-1 overflow-y-auto">
                  {summaries.length === 0 && !isLoading && (
                    <p className="p-4 text-sm text-base-content/70">
                      No summaries yet. Create one on the Text or File pages.
                    </p>
                  )}
                  <ul className="menu menu-sm">
                    {summaries.map((s) => (
                      <li key={s.id}>
                        <button
                          onClick={() => selectSummary(s.id)}
                          className={selectedId === s.id ? "active" : ""}
                        >
                          <div className="flex flex-col items-start gap-1">
                            <span className="font-medium text-xs">
                              {s.title || (s.type === "file" ? s.fileName : "Text summary")}
                            </span>
                            <span className="badge badge-ghost badge-xs">
                              {s.type === "file" ? "File" : "Text"}
                            </span>
                          </div>
                        </button>
                      </li>
                    ))}
                  </ul>
                </div>
              </div>

              <div className="w-2/3 flex flex-col">
                <div className="p-4 border-b border-base-300">
                  {isLoadingSummary && (
                    <div className="flex items-center gap-2 text-sm">
                      <Loader className="w-4 h-4 animate-spin" />
                      <span>Loading summary...</span>
                    </div>
                  )}
                  {!isLoadingSummary && selectedSummary && (
                    <div className="space-y-2">
                      <h3 className="font-semibold text-sm">{selectedSummary.title}</h3>
                      <p className="text-xs text-base-content/70">
                        {selectedSummary.type === "file"
                          ? selectedSummary.fileName
                          : "Text summary"}
                      </p>
                      <div className="mt-2 space-y-2 max-h-40 overflow-y-auto">
                        <p className="text-sm whitespace-pre-wrap">
                          {selectedSummary.summary}
                        </p>
                        {selectedSummary.refinedSummary && (
                          <p className="text-sm whitespace-pre-wrap border-t border-base-300 pt-2">
                            {selectedSummary.refinedSummary}
                          </p>
                        )}
                      </div>
                    </div>
                  )}
                  {!selectedSummary && !isLoadingSummary && (
                    <p className="text-sm text-base-content/70">
                      Select a summary from the list to start chatting.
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
                        selectedId
                          ? "Ask a follow-up question..."
                          : "Select a summary first"
                      }
                      value={question}
                      onChange={(e) => setQuestion(e.target.value)}
                      disabled={!selectedId || isAsking}
                    />
                    <button
                      type="submit"
                      className="btn btn-sm"
                      disabled={!selectedId || isAsking || !question.trim()}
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

export default PastSummariesPage;


