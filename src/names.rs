//! English map names by package key (copied from the desktop viewer, convert.rs).
pub fn map_name(key: &str) -> String {
    let table: &[(&str, &str)] = &[
        ("fury_d01", "Outbreak: Resort (Event)"), ("fury_d02", "Outbreak: Hospital (Event)"), ("fury_d03", "Outbreak: Junkyard (Event)"),
        ("muteprotocol", "M.U.T.E. Protocol (Event)"), ("rainbowismagic", "Rainbow Is Magic (Event)"),
        ("evn01_floyd", "Event-Karte „floyd“"), ("evn02_cowboy", "Event-Karte „cowboy“"), ("evn12_toky", "Event-Karte „toky“"),
        ("herefordrework", "Hereford Base (Überarbeitung)"), ("hereford", "Hereford Base"), ("harvardfaculty", "Bartlett University"),
        ("stadium2021", "Stadium (2021)"),
        ("shootingrange", "Shooting Range"), ("tutorial", "Situations"), ("clubhouse", "Clubhouse"), ("house", "House"),
        ("oregon", "Oregon"), ("plane", "Presidential Plane"), ("yacht", "Yacht"),
        ("consulate", "Consulate"), ("bank", "Bank"), ("kanal", "Kanal"), ("chalet", "Chalet"),
        ("university", "Bartlett University"), ("russiancafe", "Kafe Dostoyevsky"), ("border", "Border"),
        ("favela", "Favela"), ("temple", "Skyscraper"), ("ibiza", "Coastline"), ("themepark", "Theme Park"),
        ("tower", "Tower"), ("italy", "Villa"), ("morocco", "Fortress"), ("australia", "Outback"),
        ("countryclub", "Emerald Plains"), ("nighthaven", "Nighthaven Labs"), ("viperstrike", "Viper Strike"),
        ("stadiumalpha", "Stadium Alpha"), ("stadiumbeta", "Stadium Bravo"), ("privatecasino", "Private Casino"),
        ("mtown", "M Town"), ("menuworld", "Menü-Welt"),
    ];
    for (k, n) in table {
        if key.contains(k) {
            if key.starts_with("onb01") { return "Situations (Teil 1)".into(); }
            if key.starts_with("onb02") { return "Situations (Teil 2)".into(); }
            return n.to_string();
        }
    }
    key.to_string()
}

