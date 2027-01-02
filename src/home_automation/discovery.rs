//! mDNS auto-discovery for home automation services on the local network.
//!
//! Scans for Home Assistant, OpenHAB, and MQTT brokers via mDNS/Zeroconf.
//! Results are returned as discovered services — never auto-connected (#23).

use serde::{Deserialize, Serialize};

/// A discovered service on the local network.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiscoveredService {
    /// Type of service found.
    pub service_type: DiscoveredServiceType,
    /// Hostname.
    pub hostname: String,
    /// Port number.
    pub port: u16,
    /// IP addresses (may be multiple).
    pub ip_addresses: Vec<String>,
    /// TXT record key-value pairs.
    pub txt_records: std::collections::HashMap<String, String>,
}

/// Type of discovered service.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum DiscoveredServiceType {
    HomeAssistant,
    OpenHab,
    MqttBroker,
    Unknown,
}

impl std::fmt::Display for DiscoveredServiceType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::HomeAssistant => write!(f, "Home Assistant"),
            Self::OpenHab => write!(f, "OpenHAB"),
            Self::MqttBroker => write!(f, "MQTT Broker"),
            Self::Unknown => write!(f, "Unknown"),
        }
    }
}

/// Service types to scan for.
pub const MDNS_SERVICES: &[(&str, DiscoveredServiceType)] = &[
    (
        "_home-assistant._tcp.local.",
        DiscoveredServiceType::HomeAssistant,
    ),
    (
        "_openhab-server._tcp.local.",
        DiscoveredServiceType::OpenHab,
    ),
    ("_mqtt._tcp.local.", DiscoveredServiceType::MqttBroker),
];

/// Perform mDNS discovery scan.
///
/// Returns found services. This is a **discovery only** operation —
/// no connections are made. The user must validate and explicitly
/// connect to any discovered service (#23: mDNS spoofing defense).
///
/// An empty list is that nobody has answered. That the network could not be asked is an
/// error.
pub fn discover_services(timeout_secs: u64) -> Result<Vec<DiscoveredService>, String> {
    let wait = std::time::Duration::from_secs(timeout_secs.clamp(1, 60));
    let scans: Vec<_> = std::thread::scope(|scope| {
        let scans: Vec<_> = MDNS_SERVICES
            .iter()
            .map(|(service, _)| scope.spawn(move || crate::mdns::browse(service, wait)))
            .collect();
        let failed = |_| Err("the scan panicked".to_string());
        scans
            .into_iter()
            .map(|scan| scan.join().unwrap_or_else(failed))
            .collect()
    });
    let mut services = Vec::new();
    for (found, (_, service_type)) in scans.into_iter().zip(MDNS_SERVICES) {
        services.extend(found?.into_iter().map(|one| DiscoveredService {
            service_type: *service_type,
            hostname: one.host,
            port: one.port,
            ip_addresses: one.addresses.iter().map(|ip| ip.to_string()).collect(),
            txt_records: one.txt,
        }));
    }
    Ok(services)
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_discovered_service_type_display() {
        assert_eq!(
            DiscoveredServiceType::HomeAssistant.to_string(),
            "Home Assistant"
        );
        assert_eq!(DiscoveredServiceType::MqttBroker.to_string(), "MQTT Broker");
    }

    #[test]
    fn test_mdns_services_list() {
        assert_eq!(MDNS_SERVICES.len(), 3);
        assert_eq!(MDNS_SERVICES[0].1, DiscoveredServiceType::HomeAssistant);
    }

    #[test]
    fn what_it_finds_is_of_the_three_it_looks_for() {
        // What there is depends on the network of whoever runs this, or there is none
        for found in discover_services(1).unwrap_or_default() {
            assert_ne!(found.service_type, DiscoveredServiceType::Unknown);
            assert!(!found.ip_addresses.is_empty());
        }
    }
}
