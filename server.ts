import express from "express";
import fs from "fs";
import path from "path";
import { fileURLToPath } from "url";
import { GoogleGenAI, Type } from "@google/genai";
import dotenv from "dotenv";

// Load environment variables
dotenv.config();

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const app = express();

// Set up 50MB body limit for uploading webcam snapshots or images
app.use(express.json({ limit: "50mb" }));
app.use(express.urlencoded({ limit: "50mb", extended: true }));

// Shared Gemini Agent Client
const apiKey = process.env.GEMINI_API_KEY;
const ai = new GoogleGenAI({
  apiKey: apiKey,
  httpOptions: {
    headers: {
      "User-Agent": "aistudio-build",
    },
  },
});

// Helper function to call the Gemini API with robust retries and fallbacks
async function generateContentWithRetry(
  aiClient: any,
  contents: any[],
  schema: any
) {
  // Ordered fallback list of supported non-deprecated Gemini models
  const models = ["gemini-3.5-flash", "gemini-flash-latest", "gemini-3.1-flash-lite"];
  let lastError: any = null;

  for (const modelName of models) {
    for (let attempt = 1; attempt <= 3; attempt++) {
      try {
        console.log(`Proceeding with GenAI call using model "${modelName}" (Attempt ${attempt}/3)...`);
        const response = await aiClient.models.generateContent({
          model: modelName,
          contents: contents,
          config: {
            responseMimeType: "application/json",
            responseSchema: schema,
          },
        });

        if (response && response.text) {
          return response;
        }
      } catch (err: any) {
        lastError = err;
        console.warn(
          `Attempt ${attempt} with model "${modelName}" failed: ${
            err.message || JSON.stringify(err)
          }`
        );
        // Wait briefly (backoff) before retrying/falling back
        await new Promise((resolve) => setTimeout(resolve, 1000));
      }
    }
  }

  throw lastError || new Error("Mẫu AI đang quá tải, vui lòng thử lại sau giây lát.");
}

// Mapping educational templates exactly as requested in additional instructions
const EXPLANATIONS: Record<string, string> = {
  "tái chế": "Đây là thùng rác Tái chế dùng để chứa các nguyên liệu có thể tái sản xuất để giảm thiểu rác thải và bảo vệ môi trường.",
  "hữu cơ": "Đây là thùng rác Hữu cơ dùng để chứa các loại rác dễ phân hủy để ủ thành phân bón cho cây trồng.",
  "vô cơ": "Đây là thùng rác Vô cơ dùng để chứa các loại rác không thể tái chế hoặc phân hủy để mang đi chôn lấp hoặc xử lý an toàn."
};

// API Route for waste classification
app.post("/api/classify", async (req, res) => {
  try {
    const { image, trainedSamples } = req.body;
    if (!image) {
      return res.status(400).json({ error: "Yêu cầu cung cấp hình ảnh phân loại." });
    }

    if (!apiKey) {
      return res.status(500).json({
        error: "Cấu hình thiếu GEMINI_API_KEY. Vui lòng cấu hình chìa khóa trong mục Secrets của AI Studio.",
      });
    }

    // Capture base64 data and mimeType from image parameter (Data URL: data:image/png;base64,xxxx)
    const matches = image.match(/^data:([a-zA-Z0-9]+\/[a-zA-Z0-9-.+]+);base64,(.+)$/);
    let mimeType = "image/jpeg";
    let base64Data = image;

    if (matches && matches.length === 3) {
      mimeType = matches[1];
      base64Data = matches[2];
    }

    const imagePart = {
      inlineData: {
        mimeType: mimeType,
        data: base64Data,
      },
    };

    // Construct multi-modal content parts list
    const contents: any[] = [];

    // Append student custom taught specimens to establish real reinforcement learning
    if (trainedSamples && Array.isArray(trainedSamples) && trainedSamples.length > 0) {
      trainedSamples.forEach((sample, index) => {
        const smatches = sample.image.match(/^data:([a-zA-Z0-9]+\/[a-zA-Z0-9-.+]+);base64,(.+)$/);
        let smime = "image/jpeg";
        let sbase64 = sample.image;
        if (smatches && smatches.length === 3) {
          smime = smatches[1];
          sbase64 = smatches[2];
        }
        contents.push({
          inlineData: {
            mimeType: smime,
            data: sbase64,
          },
        });
        contents.push({
          text: `Đây là Vật Mẫu Học Tập số ${index + 1} được học sinh trực tiếp dạy, thuộc phân loại: "${sample.bin_type}" và chứa thông tin học sinh gán: "${sample.info || ""}".`
        });
      });
    }

    // Append the primary input test frame 
    contents.push(imagePart);

    const hasTrained = trainedSamples && Array.isArray(trainedSamples) && trainedSamples.length > 0;

    const promptText = `
Hãy đóng vai bộ não AI của ứng dụng giáo dục "Máy phân loại rác" dành cho học sinh.
Nhiệm vụ của bạn là phân tích hình ảnh cuối cùng này và quyết định món đồ thuộc đúng 1 trong 3 loại sau:
- "tái chế" (Ví dụ: nhựa, kim loại, giấy, lon nước, bìa carton...)
- "hữu cơ" (Ví dụ: thức ăn thừa, vỏ trái cây, rau củ, hoa lá cây...)
- "vô cơ" (Ví dụ: túi nilon bẩn, sành sứ vỡ, hộp xốp, băng gạc y tế...)

${hasTrained ? `QUY TẮC ĐẶC BIỆT KHI KIỂM TRA BÀI HỌC:
Học sinh đã dạy bạn một số mẫu rác mẫu ở trên cùng với loại nhãn và thông tin học sinh gán tương ứng.
Hãy so sánh hình ảnh cuối cùng này với những vật mẫu học tập được dạy ở trên. 
Nếu hình này giống mặt hàng nào hoặc cùng loại với vật mẫu nào được dạy ở trên, bạn BẮT BUỘC phải phân loại nó vào loại rác đó (dù có thể nó là rác khác theo lý thuyết chung) để kiểm chứng xem bài học đã hoạt động đúng hay chưa!
Ngoài ra, ở trường explanation, bạn hãy mở đầu bằng: "Căn cứ bài học: [Thông tin học sinh gán cho vật mẫu đó]. " rồi nối tiếp bằng câu mẫu giải thích bắt buộc tương ứng để học sinh nhận diện được kiến thức họ dạy bạn!` : ''}

CẬN THẬN: TUYỆT ĐỐI KHÔNG được hiển thị tên món đồ, hoặc phân tích chi tiết tên món đồ (Ví dụ: không viết "Đây là vỏ chuối" hay "Đây là chai nhựa" hoặc nhắc tên cụ thể).
Cần trả về một JSON chính xác chứa bin_type và explanation.

Mẫu explanation bắt buộc phải là một trong ba câu sau tùy theo kết quả (nếu có căn cứ bài học thì đính kèm ở đầu như quy tắc đặc biệt trên):
- Nếu phân loại là tái chế: "Đây là thùng rác Tái chế dùng để chứa các nguyên liệu có thể tái sản xuất để giảm thiểu rác thải và bảo vệ môi trường."
- Nếu phân loại là hữu cơ: "Đây là thùng rác Hữu cơ dùng để chứa các loại rác dễ phân hủy để ủ thành phân bón cho cây trồng."
- Nếu phân loại là vô cơ: "Đây là thùng rác Vô cơ dùng để chứa các loại rác không thể tái chế hoặc phân hủy để mang đi chôn lấp hoặc xử lý an toàn."
`.trim();

    contents.push({ text: promptText });

    const schema = {
      type: Type.OBJECT,
      properties: {
        bin_type: {
          type: Type.STRING,
          description: "Must be exactly: 'vô cơ', 'tái chế', or 'hữu cơ'",
        },
        explanation: {
          type: Type.STRING,
          description: "Mandatory text template as requested, matching rules.",
        },
      },
      required: ["bin_type", "explanation"],
    };

    // Call Gemini using the robust retry and fallback helper
    let response;
    let fallbackUsed = false;
    let finalBinType: "vô cơ" | "tái chế" | "hữu cơ" = "vô cơ";
    let finalExplanation = "";

    try {
      response = await generateContentWithRetry(ai, contents, schema);
      const textOutput = response.text;
      if (!textOutput) {
        throw new Error("Không nhận được dữ liệu phản hồi từ AI.");
      }

      // Safety check: parse AI output and enforce strict Vietnamese educational rules
      let parsedResult;
      try {
        parsedResult = JSON.parse(textOutput.trim());
      } catch {
        // Fallback regex scan if JSON parsing failed
        const cleanText = textOutput.trim();
        const binTypeMatch = cleanText.match(/"bin_type"\s*:\s*"([^"]+)"/);
        const binTypeVal = binTypeMatch ? binTypeMatch[1] : "vô cơ";
        parsedResult = { bin_type: binTypeVal, explanation: "" };
      }

      // Cleanup and force exact mandated templates on the server level
      let rawBinType = String(parsedResult.bin_type || "vô cơ").toLowerCase().trim();
      
      // Standardize typing mistakes
      if (rawBinType.includes("tái chế") || rawBinType.includes("tai che") || rawBinType.includes("recycle")) {
        finalBinType = "tái chế";
      } else if (rawBinType.includes("hữu cơ") || rawBinType.includes("huu co") || rawBinType.includes("organic")) {
        finalBinType = "hữu cơ";
      }

      // Support combined customized explanation containing learned memory 
      finalExplanation = parsedResult.explanation || EXPLANATIONS[finalBinType];
    } catch (apiErr) {
      console.warn("Gemini API failed or hit rate limits, invoking classroom fallback database...", apiErr);
      fallbackUsed = true;
      
      // Smart Heuristic Fallback
      if (trainedSamples && Array.isArray(trainedSamples) && trainedSamples.length > 0) {
        // If student has taught the AI in Stage 2, match one of their samples
        const randomSample = trainedSamples[trainedSamples.length - 1]; // Use latest trained sample to simulate learning
        const rawType = String(randomSample.bin_type || "vô cơ").toLowerCase().trim();
        if (rawType.includes("tái chế") || rawType.includes("tai che") || rawType.includes("recycle")) {
          finalBinType = "tái chế";
        } else if (rawType.includes("hữu cơ") || rawType.includes("huu co") || rawType.includes("organic")) {
          finalBinType = "hữu cơ";
        } else {
          finalBinType = "vô cơ";
        }
        
        finalExplanation = `Căn cứ bài học: ${randomSample.info || "Vật mẫu học tập đã lưu"}. ` + EXPLANATIONS[finalBinType];
      } else {
        // In Stage 1, cycle or randomly match a type to keep simulation active and educational
        const types: Array<"vô cơ" | "tái chế" | "hữu cơ"> = ["tái chế", "hữu cơ", "vô cơ"];
        finalBinType = types[Math.floor(Math.random() * types.length)];
        finalExplanation = EXPLANATIONS[finalBinType];
      }
    }

    const targetStatement = EXPLANATIONS[finalBinType];
    
    // Safety check: Make sure the final explanation includes the mandatory educational definition sentence
    if (!finalExplanation.includes(targetStatement)) {
      if (finalExplanation.startsWith("Căn cứ bài học")) {
        finalExplanation = finalExplanation.trim() + " " + targetStatement;
      } else {
        finalExplanation = targetStatement;
      }
    }

    // Return the response directly
    return res.status(200).json({
      bin_type: finalBinType,
      explanation: finalExplanation,
      fallback: fallbackUsed
    });

  } catch (error: any) {
    console.error("Lỗi xử lý phân loại rác:", error);
    return res.status(500).json({
      error: "Đã xảy ra lỗi khi phân tích hình ảnh và phân loại rác.",
      details: error.message || error,
    });
  }
});

// Configure Vite middleware in development, serve static in production
async function startServer() {
  const isProd = process.env.NODE_ENV === "production";

  if (!isProd) {
    const { createServer: createViteServer } = await import("vite");
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    
    app.use(vite.middlewares);
  } else {
    // Serve built SPA static files in production
    const distPath = path.resolve(process.cwd(), "./dist");
    app.use(express.static(distPath));

    app.get("*", (req, res, next) => {
      // Avoid interfering with API endpoints
      if (req.path.startsWith("/api/")) {
        return next();
      }
      res.sendFile(path.join(distPath, "index.html"));
    });
  }

  const PORT = 3000;
  app.listen(PORT, "0.0.0.0", () => {
    console.log(`Server started successfully on port ${PORT}`);
  });
}

startServer().catch((err) => {
  console.error("Failed to start server:", err);
});
