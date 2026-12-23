// SPDX-License-Identifier: MIT
// Hands the pieces of a reply to one worker thread, in order, so that writing
// them to a socket happens while the GPU computes the next token instead of
// before it (~160 us per pass on the One X).
#pragma once

#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace xllama {

class PieceQueue {
  public:
    // |sink| runs on the worker only. |failed| runs there once if it throws;
    // later pieces are dropped and finish() rethrows.
    PieceQueue(std::function<void(std::string_view)> sink, std::function<void()> failed)
        : sink_(std::move(sink)), failed_(std::move(failed)), worker_([this] { run(); }) {}
    ~PieceQueue() {
        close();
    }
    PieceQueue(const PieceQueue&) = delete;
    PieceQueue& operator=(const PieceQueue&) = delete;

    void push(std::string_view piece) {
        {
            std::lock_guard<std::mutex> lock(mu_);
            pieces_.emplace_back(piece);
        }
        cv_.notify_one();
    }
    // The same without the rethrow, for a caller already handling a failure.
    void drain() {
        close();
    }
    // Waits until every piece has reached the sink. Nothing may be pushed after.
    void finish() {
        close();
        if (error_)
            std::rethrow_exception(std::exchange(error_, nullptr));
    }

  private:
    void close() {
        if (!worker_.joinable())
            return;
        {
            std::lock_guard<std::mutex> lock(mu_);
            closed_ = true;
        }
        cv_.notify_one();
        worker_.join();
    }
    void run() {
        std::vector<std::string> batch;
        for (;;) {
            {
                std::unique_lock<std::mutex> lock(mu_);
                cv_.wait(lock, [this] { return closed_ || !pieces_.empty(); });
                if (pieces_.empty())
                    return;
                batch.swap(pieces_);
            }
            for (const auto& piece : batch) {
                if (error_)
                    break;
                try {
                    sink_(piece);
                } catch (...) {
                    error_ = std::current_exception();
                    if (failed_)
                        failed_();
                }
            }
            batch.clear();
        }
    }

    std::function<void(std::string_view)> sink_;
    std::function<void()> failed_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::vector<std::string> pieces_;
    bool closed_ = false;
    std::exception_ptr error_; // worker only, until it has been joined
    std::thread worker_;       // last: starts when the rest is ready
};

} // namespace xllama
