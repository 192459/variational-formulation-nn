import torch
import torch.nn as nn

def nn_1d(x, f, N, x_vec):

    x_train = torch.tensor(x.reshape(-1,1), dtype=torch.float32)
    y_train = torch.tensor(f.reshape(-1,1), dtype=torch.float32)

    # No hidden layer: just one linear map followed by ReLU
    model = nn.Sequential(
        nn.Linear(1, N, True),
        nn.ReLU(),
        nn.Linear(N, 1, False)
    )

    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)

    for epoch in range(2000):
        y_pred = model(x_train)
        loss = loss_fn(y_pred, y_train)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if epoch % 400 == 0:
            print(f"epoch {epoch:4d} | loss = {loss.item():.6f}")

    # Prediction
    x_pred= torch.tensor(x_vec.reshape(-1,1), dtype=torch.float32)
    with torch.no_grad():
        y_fit = model(x_pred).numpy()
    return y_fit

