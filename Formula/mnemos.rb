class Mnemos < Formula
  desc "Lightweight, token-efficient MCP Knowledge Base server for local Obsidian vaults"
  homepage "https://github.com/krisnastwn/mnemos"
  url "https://github.com/krisnastwn/mnemos/archive/refs/tags/v1.2.0.tar.gz"
  license "MIT"
  head "https://github.com/krisnastwn/mnemos.git", branch: "main"

  depends_on "rust" => :build

  def install
    system "cargo", "install", *std_cargo_args
  end

  test do
    assert_match "mnemos", shell_output("#{bin}/mnemos --version")
  end
end
