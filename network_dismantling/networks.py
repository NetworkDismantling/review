#   This file is part of the Network Dismantling review,
#   proposed in the paper "Robustness and resilience of complex networks"
#   by Oriol Artime, Marco Grassia, Manlio De Domenico, James P. Gleeson,
#   Hernán A. Makse, Giuseppe Mangioni, Matjaž Perc and Filippo Radicchi.
#
#   This is free software: you can redistribute it and/or modify
#   it under the terms of the GNU General Public License as published by
#   the Free Software Foundation, either version 3 of the License, or
#   (at your option) any later version.
#
#   The project is distributed in the hope that it will be useful,
#   but WITHOUT ANY WARRANTY; without even the implied warranty of
#   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
#   GNU General Public License for more details.
#
#   You should have received a copy of the GNU General Public License
#   along with the code.  If not, see <http://www.gnu.org/licenses/>.

"""What is known about the networks of the review: their domains, and which ones represent the same system."""
from typing import Dict, List, Optional

# As in Table 2 of the review
review_domains: Dict[str, List[str]] = {
    "biological": [
        "arenas-meta",
        "dimacs10-celegansneural",
        "foodweb-baydry",
        "foodweb-baywet",
        "maayan-figeys",
        "maayan-foodweb",
        "maayan-Stelzl",
        "maayan-vidal",
        "moreno_propro",
    ],
    "information": [
        "cfinder-google",
        "cit-HepPh",
        "citeseer",
        "com-amazon",
        "com-dblp",
        "dblp-cite",
        "dimacs10-polblogs",
        "econ-wm1",
        "linux",
        "p2p-Gnutella06",
        "p2p-Gnutella31",
        "subelj_jdk_jdk",
        "subelj_jung-j_jung-j",
        "web-EPA",
        "web-NotreDame",
        "web-Stanford",
        "web-webbase-2001",
        "wordnet-words",
    ],
    "social": [
        "advogato",
        "com-youtube",
        "corruption",
        "digg-friends",
        "douban",
        "ego-twitter",
        "email-EuAll",
        "hyves",
        "librec-ciaodvd-trust",
        "librec-filmtrust-trust",
        "loc-brightkite",
        "loc-gowalla",
        "moreno_crime_projected",
        "moreno_train_train",
        "munmun_digg_reply_LCC",
        "munmun_twitter_social",
        "opsahl-ucsocial",
        "pajek-erdos",
        "petster-cat-household",
        "petster-catdog-household",
        "petster-hamster",
        "slashdot-threads",
        "slashdot-zoo",
        "soc-Epinions1",
        "twitter_LCC",
    ],
    "technological": [
        "ARK201012_LCC",
        "dimacs9-COL",
        "dimacs9-NY",
        "eu-powergrid",
        "gridkit-eupowergrid",
        "gridkit-north_america",
        "inf-USAir97",
        "internet-topology",
        "london_transport_multiplex_aggr",
        "opsahl-openflights",
        "opsahl-powergrid",
        "oregon2_010526",
        "power-eris1176",
        "roads-california",
        "roads-northamerica",
        "roads-sanfrancisco",
        "route-views",
        "tech-RL-caida",
    ],
}

review_networks: List[str] = [network for networks in review_domains.values() for network in networks]

# Snapshots or measures of the same system, with the same type of links, or a part of a system and the whole.
# They are not independent, hence the statistics count each group as one network
SAME_SYSTEM: List[List[str]] = [
    # An ecosystem of Florida, in the dry and in the wet season
    ["foodweb-baydry", "foodweb-baywet"],
    # Interactions between human proteins
    ["maayan-figeys", "maayan-Stelzl", "maayan-vidal"],
    # Two days of August 2002
    ["p2p-Gnutella06", "p2p-Gnutella31"],
    # The second one also has the dogs
    ["petster-cat-household", "petster-catdog-household"],
    # Autonomous systems of the Internet
    ["ARK201012_LCC", "internet-topology", "oregon2_010526", "route-views"],
    # Roads of North America, and of some of its parts
    ["dimacs9-COL", "dimacs9-NY", "roads-california", "roads-northamerica", "roads-sanfrancisco"],
    # Power grid of Europe
    ["eu-powergrid", "gridkit-eupowergrid"],
    # Power grid of North America, and of the western United States
    ["gridkit-north_america", "opsahl-powergrid"],
]

_DOMAIN_OF = {network: domain for domain, networks in review_domains.items() for network in networks}
_SYSTEM_OF = {network: networks[0] for networks in SAME_SYSTEM for network in networks}


def domain_of(network: str) -> Optional[str]:
    """Return the domain of a network of the review, or None for the others."""
    return _DOMAIN_OF.get(network)


def system_of(network: str) -> str:
    """Return the same name for the networks that represent the same system."""
    return _SYSTEM_OF.get(network, network)
