import torch


class ItemEventHistory:
    """
    Looks up the events of an item that happened strictly before a query time, for any (item, time)
    pair. The Hawkes excitation at time t must only depend on these, so the window is cut relative
    to t and not to the end of the dataset. Everything lives on `device`, so a lookup is a couple of
    binary searches and one gather.
    """

    def __init__(self, user_interactions, num_items, max_len, device):
        # user_interactions: {user: [(time, item)]}, times already in args.time_unit
        pairs = [(item, t) for events in user_interactions.values() for (t, item) in events]
        items = torch.tensor([item for (item, _) in pairs], dtype=torch.long)
        times = torch.tensor([t for (_, t) in pairs], dtype=torch.float64)

        # (item, time) is packed into one sorted integer key, using the rank of the time among all
        # distinct times so that no precision is lost
        unique_times, rank = torch.unique(times, sorted=True, return_inverse=True)
        self.stride = len(unique_times) + 1
        keys, order = torch.sort(items * self.stride + rank)

        self.max_len = max_len
        self.device = device
        self.keys = keys.to(device)
        self.times = times[order].to(device)
        self.unique_times = unique_times.to(device)
        self.starts = torch.searchsorted(keys, torch.arange(num_items) * self.stride).to(device)

    def elapsed(self, items, query_times):
        """
        items, query_times: broadcastable to the same shape [...]
        returns (delta, mask), both [..., L]: time elapsed since each of the last `max_len` events
        before the query time, and which entries are real (L shrinks to the longest one needed)
        """
        items = torch.as_tensor(items, dtype=torch.long, device=self.device)
        query_times = torch.as_tensor(query_times, dtype=torch.float64, device=self.device)
        items, query_times = torch.broadcast_tensors(items, query_times)

        # number of distinct times < t, hence `end` is one past the item's last event before t
        rank = torch.searchsorted(self.unique_times, query_times.contiguous())
        end = torch.searchsorted(self.keys, items * self.stride + rank)
        count = (end - self.starts[items]).clamp(max=self.max_len)

        back = torch.arange(1, max(int(count.max()), 1) + 1, device=self.device)
        mask = back <= count.unsqueeze(-1)
        event_times = self.times[(end.unsqueeze(-1) - back).clamp(min=0)]
        # subtract in float64: day-scale unix times only resolve about 3 minutes in float32
        delta = (query_times.unsqueeze(-1) - event_times).masked_fill(~mask, 0.0)
        return delta.float(), mask
