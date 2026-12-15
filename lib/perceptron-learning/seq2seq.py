import torch
from torch import nn


class Encoder(nn.Module):
    def __init__(self, vocab_size, embedding_size, hidden_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_size, padding_idx=0)
        self.gru = nn.GRU(embedding_size, hidden_size, batch_first=True)

    def forward(self, source):
        _, hidden = self.gru(self.embedding(source))
        return hidden


class Decoder(nn.Module):
    def __init__(self, vocab_size, embedding_size, hidden_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_size, padding_idx=0)
        self.gru = nn.GRU(embedding_size, hidden_size, batch_first=True)
        self.output = nn.Linear(hidden_size, vocab_size)

    def forward(self, token, hidden):
        output, hidden = self.gru(self.embedding(token), hidden)
        return self.output(output), hidden


class Seq2Seq(nn.Module):
    def __init__(self, vocab_size, embedding_size=32, hidden_size=64):
        super().__init__()
        self.encoder = Encoder(vocab_size, embedding_size, hidden_size)
        self.decoder = Decoder(vocab_size, embedding_size, hidden_size)

    def forward(self, source, target):
        hidden = self.encoder(source)
        outputs = []
        for step in range(target.size(1)):
            logits, hidden = self.decoder(target[:, step:step + 1], hidden)
            outputs.append(logits)
        return torch.cat(outputs, dim=1)


if __name__ == "__main__":
    model = Seq2Seq(vocab_size=20)
    source = torch.randint(1, 20, (2, 4))
    target = torch.randint(1, 20, (2, 5))
    print(model(source, target).shape)
