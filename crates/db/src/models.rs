use chrono::{DateTime, Utc};
use serde::{Deserialize, Deserializer, Serialize, Serializer, ser::SerializeMap};
use sqlx::FromRow;
use uuid::Uuid;

#[derive(Debug, Clone, Serialize, Deserialize, FromRow)]
pub struct Conversation {
    pub id: Uuid,
    #[serde(default)]
    pub tenant_id: Uuid,
    pub title: Option<String>,
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone, FromRow)]
pub struct ChatHistoryMessage {
    pub id: Uuid,
    pub role: String,
    pub content: String,
}

fn serialize_optional_object<S: Serializer>(
    value: &Option<serde_json::Value>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    match value {
        Some(serde_json::Value::Object(map)) => map.serialize(serializer),
        _ => serializer.serialize_map(Some(0))?.end(),
    }
}

fn deserialize_optional_object<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<serde_json::Value>, D::Error> {
    let map = serde_json::Map::<String, serde_json::Value>::deserialize(deserializer)?;
    Ok((!map.is_empty()).then_some(serde_json::Value::Object(map)))
}

#[derive(Debug, Clone, Serialize, Deserialize, FromRow)]
pub struct Message {
    pub id: Uuid,
    pub conversation_id: Uuid,
    pub role: String,
    pub content: String,
    pub token_count: Option<i32>,
    pub created_at: DateTime<Utc>,
    #[serde(
        flatten,
        default,
        serialize_with = "serialize_optional_object",
        deserialize_with = "deserialize_optional_object"
    )]
    pub rag_metadata: Option<serde_json::Value>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn sample_message(rag_metadata: Option<serde_json::Value>) -> Message {
        Message {
            id: Uuid::nil(),
            conversation_id: Uuid::nil(),
            role: "assistant".to_string(),
            content: "reply".to_string(),
            token_count: None,
            created_at: DateTime::UNIX_EPOCH,
            rag_metadata,
        }
    }

    #[test]
    fn message_rag_metadata_round_trips_and_tolerates_non_object() {
        let none_msg = sample_message(None);
        let serialized_none = serde_json::to_value(&none_msg).unwrap();
        assert!(serialized_none.get("citations").is_none());
        let round_trip_none: Message = serde_json::from_value(serialized_none).unwrap();
        assert!(round_trip_none.rag_metadata.is_none());

        let meta = json!({
            "citations": [],
            "referenced_citations": [1],
        });
        let with_meta = sample_message(Some(meta.clone()));
        let serialized_meta = serde_json::to_value(&with_meta).unwrap();
        assert_eq!(serialized_meta["referenced_citations"], json!([1]));
        let round_trip_meta: Message = serde_json::from_value(serialized_meta).unwrap();
        assert_eq!(round_trip_meta.rag_metadata, Some(meta));

        for invalid in [serde_json::Value::Null, json!([1, 2])] {
            let msg = sample_message(Some(invalid));
            let value = serde_json::to_value(&msg).unwrap();
            assert!(value.get("rag_metadata").is_none());
            let decoded: Message = serde_json::from_value(value).unwrap();
            assert!(decoded.rag_metadata.is_none());
        }
    }
}
