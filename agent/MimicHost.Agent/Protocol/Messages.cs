using System.Text.Json;
using System.Text.Json.Serialization;

namespace MimicHost.Agent.Protocol;

/// <summary>One request from the Python core.</summary>
public sealed class AgentRequest
{
    private Dictionary<string, JsonElement> _args = new();

    [JsonPropertyName("id")] public long Id { get; set; }
    [JsonPropertyName("op")] public string Op { get; set; } = "";
    [JsonPropertyName("args")]
    public Dictionary<string, JsonElement> Args
    {
        get => _args;
        set => _args = value ?? new();
    }
}

/// <summary>One reply.  Every request gets exactly one.</summary>
public sealed class AgentReply
{
    [JsonPropertyName("id")] public long Id { get; set; }
    [JsonPropertyName("ok")] public bool Ok { get; set; }
    [JsonPropertyName("data")] public Dictionary<string, object?> Data { get; set; } = new();
    [JsonPropertyName("error")] public string? Error { get; set; }

    public static AgentReply Success(long id, Dictionary<string, object?>? data = null) =>
        new() { Id = id, Ok = true, Data = data ?? new() };

    public static AgentReply Failure(long id, string error) =>
        new() { Id = id, Ok = false, Error = error };
}

public static class Json
{
    public static readonly JsonSerializerOptions Options = new()
    {
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
        WriteIndented = false,
    };

    public static string Serialize<T>(T value) => JsonSerializer.Serialize(value, Options);
    public static T? Deserialize<T>(string json) => JsonSerializer.Deserialize<T>(json, Options);
}
